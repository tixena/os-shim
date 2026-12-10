//! Tests of the Google Drive bucket, against a server inside each test.

use super::{GoogleDriveBucket, GoogleDriveConfig, GoogleDriveCredential, Wait, backoff};
use crate::bucket::{BlockingBucket, Bucket, Condition, Depth, Guarantee, RevisionToken};
use crate::error::{ErrorKind, StorageError};
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use aws_lc_rs::encoding::{AsDer, Pkcs8V1Der};
use aws_lc_rs::rsa::{KeyPair, KeySize};
use aws_lc_rs::signature::{KeyPair as _, RSA_PKCS1_2048_8192_SHA256, UnparsedPublicKey};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use core::error::Error as _;
use core::future::ready;
use core::iter;
use core::slice;
use core::str::from_utf8;
use core::sync::atomic::{AtomicUsize, Ordering};
use core::time::Duration;
use futures_util::{AsyncReadExt as _, AsyncWriteExt as _};
use reqwest::Url;
use serde_json::{Value, json};
use std::io::{self, BufRead as _, BufReader, Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::Mutex;
use std::thread;
use std::time::UNIX_EPOCH;
use tracing::{
    Event, Level, Metadata, Subscriber,
    span::{Attributes, Id, Record},
    subscriber::with_default,
};

/// The id of the root folder every test uses.
const ROOT: &str = "root-1";

/// The access token the test token endpoint hands out.
const TOKEN: &str = "tok-1";

/// The fields every listing asks for.
const LIST_FIELDS: &str =
    "nextPageToken,files(id,name,mimeType,size,createdTime,modifiedTime,headRevisionId)";

/// 8 MiB, the size of a piece.
const PIECE: usize = 8 * 1024 * 1024;

/// The fields every upload asks for.
const UPLOAD_FIELDS: &str = "id,name,mimeType,size,createdTime,modifiedTime,headRevisionId";

/// One request the server received.
#[derive(Clone)]
struct Seen {
    /// The `Authorization` header.
    authorization: Option<String>,
    /// The body.
    body: Vec<u8>,
    /// The `Content-Range` header.
    content_range: Option<String>,
    /// The `Content-Type` header.
    content_type: Option<String>,
    /// The method.
    method: String,
    /// The path, with no query.
    path: String,
    /// The query, decoded.
    query: Vec<(String, String)>,
    /// The `Range` header.
    range: Option<String>,
}

impl Seen {
    /// The decoded form a request body holds.
    fn form(&self) -> Vec<(String, String)> {
        let url = Url::parse(&format!(
            "http://host/?{}",
            String::from_utf8_lossy(&self.body)
        ))
        .unwrap();
        url.query_pairs()
            .map(|(name, value)| (name.into_owned(), value.into_owned()))
            .collect()
    }

    /// The value of the query parameter `name`.
    fn param(&self, name: &str) -> Option<&str> {
        self.query
            .iter()
            .find(|pair| pair.0 == name)
            .map(|pair| pair.1.as_str())
    }

    /// The method and path, as `GET /path`.
    fn target(&self) -> String {
        format!("{} {}", self.method, self.path)
    }
}

/// A subscriber that counts the events logged at error level.
struct CountsErrors(Arc<AtomicUsize>);

impl Subscriber for CountsErrors {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn enter(&self, _span: &Id) {}

    fn event(&self, event: &Event<'_>) {
        if *event.metadata().level() == Level::ERROR {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn exit(&self, _span: &Id) {}

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
}

/// A boxed writer, as `write_stream` gives it.
type Writer<'bucket> = Box<dyn futures_io::AsyncWrite + Send + Unpin + 'bucket>;

/// A bucket, and what its server received.
struct Fixture {
    /// The bucket under test.
    bucket: GoogleDriveBucket,
    /// What the server received.
    log: Arc<Mutex<Vec<Seen>>>,
    /// The waits the bucket made before repeats.
    waited: Arc<Mutex<Vec<Duration>>>,
}

impl Fixture {
    /// The requests the server received so far.
    fn requests(&self) -> Vec<Seen> {
        self.log.lock().unwrap().clone()
    }

    /// The methods and paths the server received so far.
    fn targets(&self) -> Vec<String> {
        self.requests().iter().map(Seen::target).collect()
    }
}

/// A server that gives `answers` in order, one per request, and records each request.
fn serve(answers: Vec<Vec<u8>>) -> (String, Arc<Mutex<Vec<Seen>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let log = Arc::new(Mutex::new(Vec::new()));
    let pending = Arc::new(Mutex::new(VecDeque::from(answers)));
    let recorded = Arc::clone(&log);
    thread::spawn(move || {
        for incoming in listener.incoming() {
            let stream = incoming.unwrap();
            let queue = Arc::clone(&pending);
            let record = Arc::clone(&recorded);
            thread::spawn(move || handle(stream, &queue, &record));
        }
    });
    (address, log)
}

/// Answer each request on `stream` with the next answer, until none is left.
fn handle(stream: TcpStream, pending: &Mutex<VecDeque<Vec<u8>>>, log: &Mutex<Vec<Seen>>) {
    let mut writer = stream.try_clone().unwrap();
    let mut reader = BufReader::new(stream);
    while let Some(seen) = read_request(&mut reader) {
        log.lock().unwrap().push(seen);
        let next = pending.lock().unwrap().pop_front();
        let Some(answer) = next else { return };
        if answer.is_empty() {
            return;
        }
        if writer.write_all(&answer).is_err() {
            return;
        }
    }
}

/// The next request on `reader`, or `None` when the connection ends.
fn read_request(reader: &mut BufReader<TcpStream>) -> Option<Seen> {
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).ok()? == 0 {
        return None;
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_owned();
    let target = parts.next()?.to_owned();
    let mut length = 0_u64;
    let mut authorization = None;
    let mut content_range = None;
    let mut content_type = None;
    let mut range = None;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;
        let Some((name, value)) = line.trim_end().split_once(':') else {
            break;
        };
        let text = value.trim().to_owned();
        match name.to_ascii_lowercase().as_str() {
            "authorization" => authorization = Some(text),
            "content-range" => content_range = Some(text),
            "content-length" => length = text.parse().unwrap(),
            "content-type" => content_type = Some(text),
            "range" => range = Some(text),
            _ => {}
        }
    }
    let mut body = Vec::new();
    reader.take(length).read_to_end(&mut body).ok()?;
    let url = Url::parse(&format!("http://host{target}")).unwrap();
    Some(Seen {
        authorization,
        body,
        content_range,
        content_type,
        method,
        path: url.path().to_owned(),
        query: url
            .query_pairs()
            .map(|(name, value)| (name.into_owned(), value.into_owned()))
            .collect(),
        range,
    })
}

/// An HTTP answer with `status`, the header lines in `headers` and `body`.
fn reply(status: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
    let mut head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\n", body.len());
    for header in headers {
        head = format!("{head}{}: {}\r\n", header.0, header.1);
    }
    let mut answer = format!("{head}\r\n").into_bytes();
    answer.extend_from_slice(body);
    answer
}

/// A `200 OK` answer with a JSON body.
fn ok(body: &Value) -> Vec<u8> {
    reply(
        "200 OK",
        &[("Content-Type", "application/json")],
        body.to_string().as_bytes(),
    )
}

/// An answer with `status` and a JSON `body` given as text.
fn failure(status: &str, body: &str) -> Vec<u8> {
    reply(
        status,
        &[("Content-Type", "application/json")],
        body.as_bytes(),
    )
}

/// The token endpoint's answer.
fn token_answer() -> Vec<u8> {
    ok(&json!({"access_token": TOKEN}))
}

/// A listing answer holding `files`.
fn listing(files: &[Value]) -> Vec<u8> {
    ok(&json!({"files": files}))
}

/// A folder as a listing shows it.
fn folder(id: &str, name: &str) -> Value {
    json!({
        "id": id,
        "name": name,
        "mimeType": "application/vnd.google-apps.folder",
        "createdTime": "2026-12-10T15:38:56.640Z",
        "modifiedTime": "2026-12-10T15:38:56.640Z",
    })
}

/// A file as a listing shows it.
fn file(id: &str, name: &str, size: u64, revision: &str) -> Value {
    json!({
        "id": id,
        "name": name,
        "mimeType": "application/pdf",
        "size": size.to_string(),
        "createdTime": "2026-12-10T15:38:56.640Z",
        "modifiedTime": "2026-12-10T15:38:56.640Z",
        "headRevisionId": revision,
    })
}

/// `file` with its `createdTime` changed.
fn created(mut item: Value, time: &str) -> Value {
    item.as_object_mut()
        .unwrap()
        .insert("createdTime".to_owned(), json!(time));
    item
}

/// The refresh-token credential every test but the service account's uses.
fn refresh_credential() -> GoogleDriveCredential {
    GoogleDriveCredential::RefreshToken {
        client_id: "client-1".to_owned(),
        client_secret: "secret-1".to_owned(),
        refresh_token: "refresh-1".to_owned(),
    }
}

/// A wait that ends at once and records its length, and the list it records to.
fn recording_wait() -> (Wait, Arc<Mutex<Vec<Duration>>>) {
    let waited = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&waited);
    let wait: Wait = Arc::new(move |duration| {
        record.lock().unwrap().push(duration);
        Box::pin(ready(()))
    });
    (wait, waited)
}

/// A bucket with `credential` that sends a request up to `attempts` times, over a server that
/// gives `answers`.
fn start_with_attempts(
    credential: GoogleDriveCredential,
    attempts: u32,
    answers: Vec<Vec<u8>>,
) -> Fixture {
    let (address, log) = serve(answers);
    let config = GoogleDriveConfig::new(ROOT.to_owned(), credential).with_max_attempts(attempts);
    let (wait, waited) = recording_wait();
    let bucket = GoogleDriveBucket::at(config, address.clone(), format!("{address}/token"), wait);
    Fixture {
        bucket,
        log,
        waited,
    }
}

/// A bucket with `credential`, over a server that gives `answers`.
fn start_with(credential: GoogleDriveCredential, answers: Vec<Vec<u8>>) -> Fixture {
    start_with_attempts(credential, 1, answers)
}

/// A bucket that sends a request up to `attempts` times, over a server that gives the token, then
/// `answers`.
fn start_attempts(attempts: u32, answers: Vec<Vec<u8>>) -> Fixture {
    let mut all = vec![token_answer()];
    all.extend(answers);
    start_with_attempts(refresh_credential(), attempts, all)
}

/// A bucket over a server that gives the token, then `answers`.
fn start(answers: Vec<Vec<u8>>) -> Fixture {
    let mut all = vec![token_answer()];
    all.extend(answers);
    start_with(refresh_credential(), all)
}

/// Check that `seen` is a listing of `query` that carries the fixed parameters.
fn assert_listing(seen: &Seen, query: &str) {
    assert_eq!(seen.method, "GET");
    assert_eq!(seen.path, "/drive/v3/files");
    assert_eq!(seen.param("q"), Some(query));
    assert_eq!(seen.param("fields"), Some(LIST_FIELDS));
    assert_eq!(seen.param("pageSize"), Some("1000"));
    assert_eq!(seen.param("supportsAllDrives"), Some("true"));
    assert_eq!(seen.param("includeItemsFromAllDrives"), Some("true"));
    assert_eq!(seen.authorization.as_deref(), Some("Bearer tok-1"));
}

/// The query of a listing of the entries named `name` in the folder `parent`.
fn by_name(parent: &str, name: &str) -> String {
    format!("'{parent}' in parents and trashed = false and name = '{name}'")
}

/// A service account's key file around a key generated here, with that key; `private_key` replaces
/// the PEM when it is not empty.
fn service_account_key(private_key: &str) -> (String, KeyPair) {
    let pair = KeyPair::generate(KeySize::Rsa2048).unwrap();
    let der = AsDer::<Pkcs8V1Der<'static>>::as_der(&pair).unwrap();
    let encoded = STANDARD.encode(der.as_ref());
    let lines: Vec<&str> = encoded
        .as_bytes()
        .chunks(64)
        .map(|chunk| from_utf8(chunk).unwrap())
        .collect();
    let pem = format!(
        "-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----\n",
        lines.join("\n")
    );
    let text = if private_key.is_empty() {
        pem
    } else {
        private_key.to_owned()
    };
    let file = json!({
        "type": "service_account",
        "client_email": "svc@example.test",
        "private_key": text,
        "private_key_id": "kid-1",
    });
    (file.to_string(), pair)
}

/// Decode the base64url JSON `part` of a signed statement.
fn decoded(part: &str) -> Value {
    serde_json::from_slice(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()
}

/// The number the JSON object `value` holds under `name`.
fn number(value: &Value, name: &str) -> u64 {
    value.get(name).unwrap().as_u64().unwrap()
}

/// The `index`th of `items`.
fn nth<T>(items: &[T], index: usize) -> &T {
    let found = items.get(index);
    found.unwrap()
}

/// The text the JSON object `value` holds under `name`.
fn text(value: &Value, name: &str) -> String {
    value.get(name).unwrap().as_str().unwrap().to_owned()
}

/// The error of a future that must fail.
fn failed<T>(result: Result<T, StorageError>) -> StorageError {
    result.err().unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn new_sends_nothing() {
    let (address, log) = serve(vec![]);
    let config = GoogleDriveConfig::new(ROOT.to_owned(), refresh_credential());
    let (wait, _waited) = recording_wait();
    let _bucket = GoogleDriveBucket::at(config, address.clone(), format!("{address}/token"), wait);
    assert!(log.lock().unwrap().is_empty());
}

#[test]
fn the_public_constructor_takes_a_configuration() {
    let config = GoogleDriveConfig::new(ROOT.to_owned(), refresh_credential());
    assert_eq!(
        format!("{:?}", GoogleDriveBucket::new(config)),
        "GoogleDriveBucket { root_folder_id: \"root-1\", .. }"
    );
}

#[test]
fn a_blocking_bucket_wraps_a_google_drive_bucket() {
    let config = GoogleDriveConfig::new(ROOT.to_owned(), refresh_credential());
    let _blocking = BlockingBucket::new(GoogleDriveBucket::new(config)).unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn a_dyn_bucket_holds_a_google_drive_bucket() {
    let fixture = start(vec![listing(&[file("id-1", "a.txt", 3, "rev-1")])]);
    let store: Arc<dyn Bucket> = Arc::new(fixture.bucket);
    let metadata = store.head(Path::new("/a.txt")).await.unwrap();
    assert!(metadata.is_file);
}

#[tokio::test(flavor = "current_thread")]
async fn debug_prints_no_secret() {
    let (key_file, _pair) = service_account_key("");
    let key = GoogleDriveCredential::ServiceAccountKey(key_file.clone());
    let refresh = refresh_credential();
    let shown_key = format!("{key:?}");
    let shown_refresh = format!("{refresh:?}");
    assert_eq!(shown_key, "ServiceAccountKey(\"<redacted>\")");
    assert_eq!(
        shown_refresh,
        "RefreshToken { client_id: \"client-1\", client_secret: \"<redacted>\", refresh_token: \"<redacted>\" }"
    );
    let config = GoogleDriveConfig::new(ROOT.to_owned(), refresh_credential());
    let shown_config = format!("{config:?}");
    assert!(shown_config.contains("<redacted>"));
    for secret in ["secret-1", "refresh-1"] {
        assert!(!shown_config.contains(secret), "{shown_config}");
    }
    let fixture = start(vec![listing(&[file("id-1", "a.txt", 3, "rev-1")])]);
    fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    let shown_bucket = format!("{:?}", fixture.bucket);
    for secret in [TOKEN, "secret-1", "refresh-1"] {
        assert!(!shown_bucket.contains(secret), "{shown_bucket}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn the_refresh_token_login_posts_the_form_and_the_token_is_kept() {
    let fixture = start(vec![
        listing(&[file("id-1", "a.txt", 3, "rev-1")]),
        listing(&[file("id-1", "a.txt", 3, "rev-1")]),
    ]);
    fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    let seen = fixture.requests();
    assert_eq!(
        fixture.targets(),
        ["POST /token", "GET /drive/v3/files", "GET /drive/v3/files"]
    );
    let first = seen.first().unwrap();
    assert_eq!(
        first.content_type.as_deref(),
        Some("application/x-www-form-urlencoded")
    );
    let form = first.form();
    let pairs: Vec<(&str, &str)> = form
        .iter()
        .map(|pair| (pair.0.as_str(), pair.1.as_str()))
        .collect();
    assert_eq!(
        pairs,
        [
            ("grant_type", "refresh_token"),
            ("client_id", "client-1"),
            ("client_secret", "secret-1"),
            ("refresh_token", "refresh-1"),
        ]
    );
    for api in seen.iter().skip(1) {
        assert_eq!(api.authorization.as_deref(), Some("Bearer tok-1"));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn the_service_account_login_posts_a_statement_that_verifies() {
    let (key_file, pair) = service_account_key("");
    let fixture = start_with(
        GoogleDriveCredential::ServiceAccountKey(key_file),
        vec![
            token_answer(),
            listing(&[file("id-1", "a.txt", 3, "rev-1")]),
        ],
    );
    fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    let seen = fixture.requests();
    let form = seen.first().unwrap().form();
    assert_eq!(
        form.first().unwrap(),
        &(
            "grant_type".to_owned(),
            "urn:ietf:params:oauth:grant-type:jwt-bearer".to_owned()
        )
    );
    let assertion = nth(&form, 1);
    assert_eq!(assertion.0, "assertion");
    let parts: Vec<&str> = assertion.1.split('.').collect();
    assert_eq!(parts.len(), 3);
    let header = decoded(parts.first().unwrap());
    assert_eq!(text(&header, "alg"), "RS256");
    assert_eq!(text(&header, "typ"), "JWT");
    assert_eq!(text(&header, "kid"), "kid-1");
    let claims = decoded(nth(&parts, 1));
    assert_eq!(text(&claims, "iss"), "svc@example.test");
    assert_eq!(
        text(&claims, "scope"),
        "https://www.googleapis.com/auth/drive"
    );
    assert_eq!(text(&claims, "aud"), "https://oauth2.googleapis.com/token");
    assert_eq!(
        number(&claims, "exp").checked_sub(number(&claims, "iat")),
        Some(3600)
    );
    let signed = format!("{}.{}", parts.first().unwrap(), nth(&parts, 1));
    let signature = URL_SAFE_NO_PAD.decode(nth(&parts, 2)).unwrap();
    UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, pair.public_key().as_ref())
        .verify(signed.as_bytes(), &signature)
        .unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn a_key_file_that_cannot_sign_is_invalid_input_and_sends_nothing() {
    let (lacking, _pair) = service_account_key("");
    let mut lacking_a_field: Value = serde_json::from_str(&lacking).unwrap();
    lacking_a_field
        .as_object_mut()
        .unwrap()
        .remove("private_key_id");
    let (not_pkcs8, _other) =
        service_account_key("-----BEGIN PRIVATE KEY-----\naGVsbG8=\n-----END PRIVATE KEY-----\n");
    let (not_pem, _third) = service_account_key("not a pem");
    for key_file in [
        "this is not json".to_owned(),
        lacking_a_field.to_string(),
        not_pkcs8,
        not_pem,
    ] {
        let fixture = start_with(
            GoogleDriveCredential::ServiceAccountKey(key_file),
            vec![token_answer()],
        );
        let error = failed(fixture.bucket.head(Path::new("/a.txt")).await);
        assert_eq!(error.kind(), ErrorKind::InvalidInput, "{error}");
        assert!(fixture.requests().is_empty());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn the_token_endpoint_answering_400_is_permission_denied_with_the_answer() {
    let fixture = start_with(
        refresh_credential(),
        vec![failure("400 Bad Request", "{\"error\":\"invalid_grant\"}")],
    );
    let error = failed(fixture.bucket.head(Path::new("/a.txt")).await);
    assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    let message = error.to_string();
    assert!(
        message.contains("400") && message.contains("invalid_grant"),
        "{message}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn the_token_endpoint_answering_a_server_failure_is_unavailable() {
    for status in [
        "429 Too Many Requests",
        "500 Internal Server Error",
        "502 Bad Gateway",
        "503 Service Unavailable",
        "504 Gateway Timeout",
    ] {
        let fixture = start_with(refresh_credential(), vec![failure(status, "{}")]);
        let error = failed(fixture.bucket.head(Path::new("/a.txt")).await);
        assert_eq!(error.kind(), ErrorKind::Unavailable, "{status}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_401_gets_one_new_token_and_the_request_is_sent_again() {
    let fixture = start_with(
        refresh_credential(),
        vec![
            token_answer(),
            failure("401 Unauthorized", "{}"),
            ok(&json!({"access_token": "tok-2"})),
            listing(&[file("id-1", "a.txt", 3, "rev-1")]),
        ],
    );
    let metadata = fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    assert!(metadata.is_file);
    assert_eq!(
        fixture.targets(),
        [
            "POST /token",
            "GET /drive/v3/files",
            "POST /token",
            "GET /drive/v3/files"
        ]
    );
    let seen = fixture.requests();
    assert_eq!(nth(&seen, 3).authorization.as_deref(), Some("Bearer tok-2"));
    assert_eq!(nth(&seen, 1).query, nth(&seen, 3).query);
}

#[tokio::test(flavor = "current_thread")]
async fn two_401s_in_a_row_are_permission_denied() {
    let fixture = start_with(
        refresh_credential(),
        vec![
            token_answer(),
            failure("401 Unauthorized", "{}"),
            token_answer(),
            failure("401 Unauthorized", "{}"),
        ],
    );
    let error = failed(fixture.bucket.head(Path::new("/a.txt")).await);
    assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    assert_eq!(fixture.requests().len(), 4);
}

#[tokio::test(flavor = "current_thread")]
async fn get_sends_a_listing_per_name_then_the_download() {
    let fixture = start(vec![
        listing(&[folder("id-1", "reports")]),
        listing(&[file("id-2", "q3.pdf", 22, "rev-1")]),
        reply("200 OK", &[], b"%PDF-1.7 third quarter"),
    ]);
    let (bytes, token) = fixture
        .bucket
        .get(Path::new("/reports/q3.pdf"))
        .await
        .unwrap();
    assert_eq!(bytes, b"%PDF-1.7 third quarter");
    assert_eq!(token.as_str(), "rev-1");
    assert_eq!(
        fixture.targets(),
        [
            "POST /token",
            "GET /drive/v3/files",
            "GET /drive/v3/files",
            "GET /drive/v3/files/id-2"
        ]
    );
    let seen = fixture.requests();
    assert_listing(nth(&seen, 1), &by_name(ROOT, "reports"));
    assert_listing(nth(&seen, 2), &by_name("id-1", "q3.pdf"));
    let download = nth(&seen, 3);
    assert_eq!(download.param("alt"), Some("media"));
    assert_eq!(download.param("supportsAllDrives"), Some("true"));
    assert_eq!(download.authorization.as_deref(), Some("Bearer tok-1"));
}

#[tokio::test(flavor = "current_thread")]
async fn a_name_is_escaped_in_the_query() {
    let fixture = start(vec![listing(&[])]);
    let error = failed(fixture.bucket.get(Path::new("/it's a \\ name.txt")).await);
    assert_eq!(error.kind(), ErrorKind::NotFound);
    let seen = fixture.requests();
    assert_eq!(
        nth(&seen, 1).param("q"),
        Some("'root-1' in parents and trashed = false and name = 'it\\'s a \\\\ name.txt'")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_name_that_differs_only_in_case_is_not_found() {
    let fixture = start(vec![listing(&[file("id-1", "a.txt", 3, "rev-1")])]);
    let error = failed(fixture.bucket.head(Path::new("/A.TXT")).await);
    assert_eq!(error.kind(), ErrorKind::NotFound);
}

#[tokio::test(flavor = "current_thread")]
async fn of_two_entries_with_one_name_the_oldest_then_the_lowest_id_is_the_entry() {
    let older = created(
        file("id-9", "a.txt", 1, "rev-old"),
        "2026-01-01T00:00:00.000Z",
    );
    let newer = created(
        file("id-1", "a.txt", 2, "rev-new"),
        "2026-06-01T00:00:00.000Z",
    );
    let tie_low = file("id-1", "a.txt", 3, "rev-low");
    let tie_high = file("id-2", "a.txt", 4, "rev-high");
    let cases = [
        (vec![older.clone(), newer.clone()], "rev-old"),
        (vec![newer, older], "rev-old"),
        (vec![tie_low.clone(), tie_high.clone()], "rev-low"),
        (vec![tie_high, tie_low], "rev-low"),
    ];
    for (entries, expected) in cases {
        let fixture = start(vec![listing(&entries)]);
        let metadata = fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
        assert_eq!(metadata.revision.unwrap().as_str(), expected);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn google_items_are_not_entries() {
    let document = json!({"id": "d", "name": "plan", "mimeType": "application/vnd.google-apps.document", "createdTime": "2020-01-01T00:00:00.000Z", "modifiedTime": "2020-01-01T00:00:00.000Z"});
    let shortcut = json!({"id": "s", "name": "plan", "mimeType": "application/vnd.google-apps.shortcut", "createdTime": "2020-01-01T00:00:00.000Z", "modifiedTime": "2020-01-01T00:00:00.000Z"});
    let upload = file("id-up", "plan", 5, "rev-up");
    let fixture = start(vec![listing(&[document.clone(), shortcut.clone(), upload])]);
    let metadata = fixture.bucket.head(Path::new("/plan")).await.unwrap();
    assert_eq!(metadata.revision.unwrap().as_str(), "rev-up");
    let only_google = [
        start(vec![listing(slice::from_ref(&document))]),
        start(vec![listing(slice::from_ref(&shortcut))]),
    ];
    for alone in only_google {
        let error = failed(alone.bucket.get(Path::new("/plan")).await);
        assert_eq!(error.kind(), ErrorKind::NotFound);
    }
    let for_head = start(vec![listing(slice::from_ref(&document))]);
    assert_eq!(
        failed(for_head.bucket.head(Path::new("/plan")).await).kind(),
        ErrorKind::NotFound
    );
    let for_delete = start(vec![listing(&[shortcut])]);
    for_delete
        .bucket
        .delete(Path::new("/plan"), &Condition::None)
        .await
        .unwrap();
    assert_eq!(for_delete.requests().len(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn names_that_are_not_one_name_are_not_entries() {
    let odd = ["x/y.txt", ".", ".."];
    let items: Vec<Value> = odd
        .iter()
        .map(|name| file("id-1", name, 1, "rev-1"))
        .collect();
    let fixture = start(vec![listing(&items)]);
    let entries = fixture
        .bucket
        .list(Path::new("/"), Depth::Children)
        .await
        .unwrap();
    assert!(entries.is_empty());
    for name in odd {
        let each = start(vec![listing(&[file("id-1", name, 1, "rev-1")])]);
        let error = failed(each.bucket.head(Path::new("/x")).await);
        assert_eq!(error.kind(), ErrorKind::NotFound, "{name}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_listing_with_a_next_page_token_is_asked_again() {
    let first =
        ok(&json!({"files": [file("id-1", "a.txt", 1, "rev-1")], "nextPageToken": "page-2"}));
    let fixture = start(vec![first, listing(&[file("id-2", "b.txt", 2, "rev-2")])]);
    let entries = fixture
        .bucket
        .list(Path::new("/"), Depth::Children)
        .await
        .unwrap();
    let names: Vec<_> = entries.iter().map(|entry| entry.path.clone()).collect();
    assert_eq!(names, [Path::new("/a.txt"), Path::new("/b.txt")]);
    let seen = fixture.requests();
    assert_eq!(nth(&seen, 1).param("pageToken"), None);
    assert_eq!(nth(&seen, 2).param("pageToken"), Some("page-2"));
    assert_eq!(
        nth(&seen, 2).param("q"),
        Some("'root-1' in parents and trashed = false")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn head_answers_a_root_a_folder_and_a_file() {
    let root = start(vec![]);
    let metadata = root.bucket.head(Path::new("/")).await.unwrap();
    assert!(metadata.is_dir && !metadata.is_file);
    assert!(root.requests().is_empty());

    let fixture = start(vec![
        listing(&[folder("id-1", "reports")]),
        listing(&[folder("id-1", "reports")]),
        listing(&[file("id-2", "q3.pdf", 22, "rev-1")]),
    ]);
    let found = fixture.bucket.head(Path::new("/reports")).await.unwrap();
    assert!(found.is_dir && !found.is_file);
    assert_eq!(found.len, 0);
    assert!(found.revision.is_none());
    assert_eq!(
        found.modified,
        Some(UNIX_EPOCH + Duration::from_millis(1_796_917_136_640))
    );
    let again = fixture
        .bucket
        .head(Path::new("/reports/q3.pdf"))
        .await
        .unwrap();
    assert!(again.is_file && !again.is_dir);
    assert_eq!(again.len, 22);
    assert_eq!(again.revision.unwrap().as_str(), "rev-1");
}

#[tokio::test(flavor = "current_thread")]
async fn head_walks_its_path_every_time() {
    let fixture = start(vec![
        listing(&[file("id-1", "a.txt", 3, "rev-1")]),
        listing(&[file("id-1", "a.txt", 3, "rev-1")]),
    ]);
    fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    assert_eq!(
        fixture.targets(),
        ["POST /token", "GET /drive/v3/files", "GET /drive/v3/files"]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_listing_answered_200_with_a_body_that_is_not_json_is_other() {
    let fixture = start(vec![reply("200 OK", &[], b"<html>not json</html>")]);
    let error = failed(fixture.bucket.head(Path::new("/a.txt")).await);
    assert_eq!(error.kind(), ErrorKind::Other, "{error}");
}

#[tokio::test(flavor = "current_thread")]
async fn a_time_that_does_not_parse_is_none() {
    let mut item = file("id-1", "a.txt", 3, "rev-1");
    item.as_object_mut()
        .unwrap()
        .insert("modifiedTime".to_owned(), json!("yesterday"));
    let fixture = start(vec![listing(&[item])]);
    let metadata = fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    assert!(metadata.modified.is_none());
}

#[tokio::test(flavor = "current_thread")]
async fn get_answers_the_wrong_kinds() {
    let root = start(vec![]);
    assert_eq!(
        failed(root.bucket.get(Path::new("/")).await).kind(),
        ErrorKind::IsADirectory
    );
    assert!(root.requests().is_empty());

    let folder_fixture = start(vec![listing(&[folder("id-1", "reports")])]);
    assert_eq!(
        failed(folder_fixture.bucket.get(Path::new("/reports")).await).kind(),
        ErrorKind::IsADirectory
    );
    let below = start(vec![listing(&[file("id-1", "a.txt", 3, "rev-1")])]);
    assert_eq!(
        failed(below.bucket.get(Path::new("/a.txt/b")).await).kind(),
        ErrorKind::NotADirectory
    );
    let nothing = start(vec![listing(&[])]);
    assert_eq!(
        failed(nothing.bucket.get(Path::new("/a.txt")).await).kind(),
        ErrorKind::NotFound
    );
    let mut item = file("id-1", "a.txt", 3, "rev-1");
    item.as_object_mut().unwrap().remove("headRevisionId");
    let untokened = start(vec![listing(&[item])]);
    let error = failed(untokened.bucket.get(Path::new("/a.txt")).await);
    assert_eq!(error.kind(), ErrorKind::Other);
    assert_eq!(error.to_string(), "the answer carries no headRevisionId");
}

/// The bytes `get_range` answers for a file of `size` bytes, and the `Range` header it sent.
async fn ranged(
    size: u64,
    offset: u64,
    length: u64,
    download: Vec<u8>,
) -> (Vec<u8>, Option<String>) {
    let fixture = start(vec![
        listing(&[file("id-1", "a.bin", size, "rev-1")]),
        download,
    ]);
    let bytes = fixture
        .bucket
        .get_range(Path::new("/a.bin"), offset, length)
        .await
        .unwrap();
    let requests = fixture.requests();
    let sent = requests.get(2).map(|seen| seen.range.clone().unwrap());
    if sent.is_none() {
        assert_eq!(requests.len(), 2);
    }
    (bytes, sent)
}

#[tokio::test(flavor = "current_thread")]
async fn get_range_sends_the_range_it_needs() {
    let partial = |body: &[u8]| reply("206 Partial Content", &[], body);
    let (bytes, first) = ranged(22, 5, 3, partial(b"1.7")).await;
    assert_eq!(bytes, b"1.7");
    assert_eq!(first.as_deref(), Some("bytes=5-7"));
    let (_, second) = ranged(10, 8, 100, partial(b"ij")).await;
    assert_eq!(second.as_deref(), Some("bytes=8-9"));
    let (_, third) = ranged(10, 0, u64::MAX, partial(b"abcdefghij")).await;
    assert_eq!(third.as_deref(), Some("bytes=0-9"));
    let (_, fourth) = ranged(10, 9, u64::MAX, partial(b"j")).await;
    assert_eq!(fourth.as_deref(), Some("bytes=9-9"));
}

#[tokio::test(flavor = "current_thread")]
async fn get_range_that_reaches_nothing_sends_no_download() {
    let cases = [
        (10, 10, 5),
        (10, 99, 5),
        (10, u64::MAX, 5),
        (10, 3, 0),
        (0, 0, 5),
        (0, 0, 0),
    ];
    for (size, offset, length) in cases {
        let (bytes, sent) = ranged(size, offset, length, partial_never()).await;
        assert!(
            bytes.is_empty() && sent.is_none(),
            "{size} {offset} {length}"
        );
    }
}

/// An answer the tests that send no download never give.
fn partial_never() -> Vec<u8> {
    reply("500 Internal Server Error", &[], b"")
}

#[tokio::test(flavor = "current_thread")]
async fn get_range_answered_416_is_empty() {
    let (bytes, sent) = ranged(10, 2, 3, reply("416 Range Not Satisfiable", &[], b"")).await;
    assert_eq!(bytes, b"");
    assert_eq!(sent.as_deref(), Some("bytes=2-4"));
}

#[tokio::test(flavor = "current_thread")]
async fn get_range_answers_the_wrong_kinds_whatever_the_range() {
    for (offset, length) in [(0, 5), (99, 5), (0, 0)] {
        let folder_fixture = start(vec![listing(&[folder("id-1", "reports")])]);
        let error = failed(
            folder_fixture
                .bucket
                .get_range(Path::new("/reports"), offset, length)
                .await,
        );
        assert_eq!(error.kind(), ErrorKind::IsADirectory);
        let nothing = start(vec![listing(&[])]);
        let missing = failed(
            nothing
                .bucket
                .get_range(Path::new("/reports"), offset, length)
                .await,
        );
        assert_eq!(missing.kind(), ErrorKind::NotFound);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn put_of_a_new_file_is_one_multipart_post() {
    let fixture = start(vec![
        listing(&[folder("id-1", "reports")]),
        listing(&[]),
        ok(&file("id-2", "q3.pdf", 22, "rev-1")),
    ]);
    let token = fixture
        .bucket
        .put(
            Path::new("/reports/q3.pdf"),
            b"%PDF-1.7 third quarter",
            &Condition::Absent,
        )
        .await
        .unwrap();
    assert_eq!(token.as_str(), "rev-1");
    assert_eq!(
        fixture.targets(),
        [
            "POST /token",
            "GET /drive/v3/files",
            "GET /drive/v3/files",
            "POST /upload/drive/v3/files"
        ]
    );
    let seen = fixture.requests();
    let upload = nth(&seen, 3);
    assert_eq!(upload.param("uploadType"), Some("multipart"));
    assert_eq!(upload.param("supportsAllDrives"), Some("true"));
    assert_eq!(upload.param("fields"), Some(UPLOAD_FIELDS));
    let content_type = upload.content_type.clone().unwrap();
    assert_eq!(content_type, "multipart/related; boundary=os-shim-part");
    let expected = "--os-shim-part\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{\"name\":\"q3.pdf\",\"parents\":[\"id-1\"]}\r\n--os-shim-part\r\nContent-Type: application/octet-stream\r\n\r\n%PDF-1.7 third quarter\r\n--os-shim-part--";
    assert_eq!(String::from_utf8(upload.body.clone()).unwrap(), expected);
}

#[tokio::test(flavor = "current_thread")]
async fn put_of_bytes_that_hold_the_boundary_uses_another_boundary() {
    let bytes = b"before --os-shim-part after";
    let fixture = start(vec![listing(&[]), ok(&file("id-2", "a.bin", 27, "rev-1"))]);
    fixture
        .bucket
        .put(Path::new("/a.bin"), bytes, &Condition::None)
        .await
        .unwrap();
    let seen = fixture.requests();
    let upload = seen.last().unwrap();
    let content_type = upload.content_type.clone().unwrap();
    let boundary = content_type
        .strip_prefix("multipart/related; boundary=")
        .unwrap();
    assert_ne!(boundary, "os-shim-part");
    assert!(
        !bytes
            .windows(boundary.len().saturating_add(2))
            .any(|window| window == format!("--{boundary}").as_bytes())
    );
    let head = format!(
        "--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{{\"name\":\"a.bin\",\"parents\":[\"root-1\"]}}\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n"
    );
    let tail = format!("\r\n--{boundary}--");
    let body = upload.body.strip_prefix(head.as_bytes()).unwrap();
    assert_eq!(body.strip_suffix(tail.as_bytes()).unwrap(), bytes);
}

#[tokio::test(flavor = "current_thread")]
async fn put_over_an_existing_file_is_one_media_patch() {
    let fixture = start(vec![
        listing(&[file("id-7", "a.txt", 3, "rev-1")]),
        ok(&file("id-7", "a.txt", 5, "rev-2")),
    ]);
    let token = fixture
        .bucket
        .put(
            Path::new("/a.txt"),
            b"hello",
            &Condition::Matches(RevisionToken::new("rev-1")),
        )
        .await
        .unwrap();
    assert_eq!(token.as_str(), "rev-2");
    let seen = fixture.requests();
    let upload = seen.last().unwrap();
    assert_eq!(upload.target(), "PATCH /upload/drive/v3/files/id-7");
    assert_eq!(upload.param("uploadType"), Some("media"));
    assert_eq!(upload.param("fields"), Some(UPLOAD_FIELDS));
    assert_eq!(
        upload.content_type.as_deref(),
        Some("application/octet-stream")
    );
    assert_eq!(upload.body, b"hello");
}

#[tokio::test(flavor = "current_thread")]
async fn put_above_five_million_bytes_opens_a_session() {
    let bytes = vec![b'x'; 5_000_001];
    let (address, log) = serve(vec![ok(&file("id-2", "big.bin", 5_000_001, "rev-1"))]);
    let session = format!("{address}/session/abc");
    let fixture = start_with(
        refresh_credential(),
        vec![
            token_answer(),
            listing(&[]),
            reply("200 OK", &[("Location", &session)], b""),
        ],
    );
    let token = fixture
        .bucket
        .put(Path::new("/big.bin"), &bytes, &Condition::None)
        .await
        .unwrap();
    assert_eq!(token.as_str(), "rev-1");
    let seen = fixture.requests();
    let opened = seen.last().unwrap();
    assert_eq!(opened.target(), "POST /upload/drive/v3/files");
    assert_eq!(opened.param("uploadType"), Some("resumable"));
    assert_eq!(
        String::from_utf8(opened.body.clone()).unwrap(),
        "{\"name\":\"big.bin\",\"parents\":[\"root-1\"]}"
    );
    let sent = log.lock().unwrap().clone();
    assert_eq!(sent.len(), 1);
    let transfer = sent.first().unwrap();
    assert_eq!(transfer.target(), "PUT /session/abc");
    assert!(transfer.authorization.is_none());
    assert_eq!(
        transfer.content_type.as_deref(),
        Some("application/octet-stream")
    );
    assert_eq!(transfer.body.len(), 5_000_001);
}

#[tokio::test(flavor = "current_thread")]
async fn put_above_five_million_bytes_over_a_file_patches_the_session() {
    let bytes = vec![b'x'; 5_000_001];
    let (address, log) = serve(vec![ok(&file("id-7", "big.bin", 5_000_001, "rev-2"))]);
    let session = format!("{address}/session/def");
    let fixture = start(vec![
        listing(&[file("id-7", "big.bin", 3, "rev-1")]),
        reply("200 OK", &[("Location", &session)], b""),
    ]);
    let token = fixture
        .bucket
        .put(Path::new("/big.bin"), &bytes, &Condition::None)
        .await
        .unwrap();
    assert_eq!(token.as_str(), "rev-2");
    let seen = fixture.requests();
    let opened = seen.last().unwrap();
    assert_eq!(opened.target(), "PATCH /upload/drive/v3/files/id-7");
    assert_eq!(opened.param("uploadType"), Some("resumable"));
    assert_eq!(opened.body, b"");
    let sent = log.lock().unwrap().clone();
    assert_eq!(sent.first().unwrap().target(), "PUT /session/def");
    assert!(sent.first().unwrap().authorization.is_none());
}

#[tokio::test(flavor = "current_thread")]
async fn put_without_a_revision_in_the_answer_is_other() {
    let mut item = file("id-2", "a.txt", 1, "rev-1");
    item.as_object_mut().unwrap().remove("headRevisionId");
    let fixture = start(vec![listing(&[]), ok(&item)]);
    let error = failed(
        fixture
            .bucket
            .put(Path::new("/a.txt"), b"x", &Condition::None)
            .await,
    );
    assert_eq!(error.kind(), ErrorKind::Other);
}

#[tokio::test(flavor = "current_thread")]
async fn put_that_must_fail_sends_no_upload() {
    let rev = || Condition::Matches(RevisionToken::new("rev-9"));
    let stored = || listing(&[file("id-1", "a.txt", 3, "rev-1")]);
    let cases: Vec<(&str, Vec<Vec<u8>>, Condition, ErrorKind)> = vec![
        ("/", vec![], Condition::None, ErrorKind::IsADirectory),
        (
            "/d",
            vec![listing(&[folder("id-1", "d")])],
            Condition::None,
            ErrorKind::IsADirectory,
        ),
        (
            "/a.txt/b",
            vec![stored()],
            Condition::None,
            ErrorKind::NotADirectory,
        ),
        (
            "/gone/b",
            vec![listing(&[])],
            Condition::None,
            ErrorKind::NotFound,
        ),
        (
            "/a.txt",
            vec![stored()],
            Condition::Absent,
            ErrorKind::AlreadyExists,
        ),
        (
            "/a.txt",
            vec![stored()],
            rev(),
            ErrorKind::PreconditionFailed,
        ),
        (
            "/a.txt",
            vec![listing(&[])],
            rev(),
            ErrorKind::PreconditionFailed,
        ),
    ];
    for (path, answers, condition, kind) in cases {
        let fixture = start(answers);
        let error = failed(fixture.bucket.put(Path::new(path), b"x", &condition).await);
        assert_eq!(error.kind(), kind, "{path}");
        assert!(
            fixture
                .targets()
                .iter()
                .all(|target| !target.contains("upload")),
            "{path}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn delete_removes_a_file_for_good() {
    let fixture = start(vec![
        listing(&[file("id-1", "a.txt", 3, "rev-1")]),
        reply("204 No Content", &[], b""),
    ]);
    fixture
        .bucket
        .delete(
            Path::new("/a.txt"),
            &Condition::Matches(RevisionToken::new("rev-1")),
        )
        .await
        .unwrap();
    let seen = fixture.requests();
    assert_eq!(seen.len(), 3);
    let removal = seen.last().unwrap();
    assert_eq!(removal.target(), "DELETE /drive/v3/files/id-1");
    assert_eq!(removal.param("supportsAllDrives"), Some("true"));
    assert!(seen.iter().all(|request| request.method != "PATCH"));
}

#[tokio::test(flavor = "current_thread")]
async fn delete_of_a_missing_path_succeeds_unless_it_matches() {
    for condition in [Condition::None, Condition::Absent] {
        let fixture = start(vec![listing(&[])]);
        fixture
            .bucket
            .delete(Path::new("/a.txt"), &condition)
            .await
            .unwrap();
        assert_eq!(fixture.requests().len(), 2);
    }
    let fixture = start(vec![listing(&[])]);
    let error = failed(
        fixture
            .bucket
            .delete(
                Path::new("/a.txt"),
                &Condition::Matches(RevisionToken::new("rev-1")),
            )
            .await,
    );
    assert_eq!(error.kind(), ErrorKind::PreconditionFailed);
}

#[tokio::test(flavor = "current_thread")]
async fn delete_that_must_fail_sends_no_delete() {
    let stored = || listing(&[file("id-1", "a.txt", 3, "rev-1")]);
    let cases: Vec<(&str, Vec<Vec<u8>>, Condition, ErrorKind)> = vec![
        (
            "/a.txt",
            vec![stored()],
            Condition::Absent,
            ErrorKind::AlreadyExists,
        ),
        (
            "/a.txt",
            vec![stored()],
            Condition::Matches(RevisionToken::new("rev-9")),
            ErrorKind::PreconditionFailed,
        ),
        (
            "/d",
            vec![listing(&[folder("id-1", "d")])],
            Condition::None,
            ErrorKind::IsADirectory,
        ),
        ("/", vec![], Condition::None, ErrorKind::IsADirectory),
        (
            "/a.txt/b",
            vec![stored()],
            Condition::None,
            ErrorKind::NotADirectory,
        ),
    ];
    for (path, answers, condition, kind) in cases {
        let fixture = start(answers);
        let error = failed(fixture.bucket.delete(Path::new(path), &condition).await);
        assert_eq!(error.kind(), kind, "{path}");
        assert!(
            fixture
                .requests()
                .iter()
                .all(|seen| seen.method != "DELETE"),
            "{path}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn list_children_sends_one_listing_and_sorts_by_path() {
    let fixture = start(vec![
        listing(&[folder("id-1", "reports")]),
        listing(&[
            file("id-3", "b.txt", 1, "rev-1"),
            folder("id-2", "a"),
            file("id-4", "c.txt", 1, "rev-2"),
        ]),
    ]);
    let entries = fixture
        .bucket
        .list(Path::new("/reports/../reports"), Depth::Children)
        .await
        .unwrap();
    let shown: Vec<_> = entries
        .iter()
        .map(|entry| (entry.path.clone(), entry.is_dir, entry.is_file))
        .collect();
    assert_eq!(
        shown,
        [
            (Path::new("/reports/a").to_path_buf(), true, false),
            (Path::new("/reports/b.txt").to_path_buf(), false, true),
            (Path::new("/reports/c.txt").to_path_buf(), false, true),
        ]
    );
    assert_eq!(fixture.requests().len(), 3);
    let seen = fixture.requests();
    assert_listing(nth(&seen, 2), "'id-1' in parents and trashed = false");
}

#[tokio::test(flavor = "current_thread")]
async fn list_all_sends_one_more_listing_per_folder() {
    let fixture = start(vec![
        listing(&[folder("id-1", "a"), file("id-2", "z.txt", 1, "rev-1")]),
        listing(&[folder("id-3", "b"), file("id-4", "x.txt", 1, "rev-2")]),
        listing(&[file("id-5", "y.txt", 1, "rev-3")]),
    ]);
    let entries = fixture
        .bucket
        .list(Path::new("/"), Depth::All)
        .await
        .unwrap();
    let paths: Vec<_> = entries.iter().map(|entry| entry.path.clone()).collect();
    assert_eq!(
        paths,
        [
            Path::new("/a"),
            Path::new("/a/b"),
            Path::new("/a/b/y.txt"),
            Path::new("/a/x.txt"),
            Path::new("/z.txt"),
        ]
    );
    assert_eq!(fixture.requests().len(), 4);
}

#[tokio::test(flavor = "current_thread")]
async fn list_of_a_missing_folder_is_empty_and_of_a_file_is_not_a_directory() {
    let missing = start(vec![listing(&[])]);
    assert!(
        missing
            .bucket
            .list(Path::new("/gone"), Depth::Children)
            .await
            .unwrap()
            .is_empty()
    );
    let stored = start(vec![listing(&[file("id-1", "a.txt", 1, "rev-1")])]);
    let error = failed(
        stored
            .bucket
            .list(Path::new("/a.txt"), Depth::Children)
            .await,
    );
    assert_eq!(error.kind(), ErrorKind::NotADirectory);
    let above = start(vec![listing(&[file("id-1", "a.txt", 1, "rev-1")])]);
    let below = failed(
        above
            .bucket
            .list(Path::new("/a.txt/b"), Depth::Children)
            .await,
    );
    assert_eq!(below.kind(), ErrorKind::NotADirectory);
}

#[tokio::test(flavor = "current_thread")]
async fn every_row_of_the_error_table_has_its_kind() {
    let quota = "{\"error\":{\"code\":403,\"message\":\"The user's Drive storage quota has been exceeded.\",\"errors\":[{\"reason\":\"storageQuotaExceeded\"}]}}";
    let denied = |reason: &str| {
        format!(
            "{{\"error\":{{\"code\":403,\"message\":\"no\",\"errors\":[{{\"reason\":\"{reason}\"}}]}}}}"
        )
    };
    let cases: Vec<(&str, String, ErrorKind)> = vec![
        ("404 Not Found", "{}".to_owned(), ErrorKind::NotFound),
        (
            "403 Forbidden",
            denied("fileNotDownloadable"),
            ErrorKind::Unsupported,
        ),
        (
            "403 Forbidden",
            denied("rateLimitExceeded"),
            ErrorKind::Unavailable,
        ),
        (
            "403 Forbidden",
            denied("userRateLimitExceeded"),
            ErrorKind::Unavailable,
        ),
        (
            "429 Too Many Requests",
            "{}".to_owned(),
            ErrorKind::Unavailable,
        ),
        (
            "500 Internal Server Error",
            "{}".to_owned(),
            ErrorKind::Unavailable,
        ),
        ("502 Bad Gateway", "{}".to_owned(), ErrorKind::Unavailable),
        (
            "503 Service Unavailable",
            "{}".to_owned(),
            ErrorKind::Unavailable,
        ),
        (
            "504 Gateway Timeout",
            "{}".to_owned(),
            ErrorKind::Unavailable,
        ),
        (
            "403 Forbidden",
            denied("insufficientFilePermissions"),
            ErrorKind::PermissionDenied,
        ),
        (
            "403 Forbidden",
            quota.to_owned(),
            ErrorKind::PermissionDenied,
        ),
        ("400 Bad Request", "{}".to_owned(), ErrorKind::Other),
    ];
    for (status, body, kind) in cases {
        let fixture = start(vec![
            listing(&[file("id-1", "a.txt", 3, "rev-1")]),
            failure(status, &body),
        ]);
        let error = failed(fixture.bucket.get(Path::new("/a.txt")).await);
        assert_eq!(error.kind(), kind, "{status} {body}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn an_error_message_names_the_status_the_reason_and_the_message() {
    let quota = "{\"error\":{\"code\":403,\"message\":\"The user's Drive storage quota has been exceeded.\",\"errors\":[{\"reason\":\"storageQuotaExceeded\"}]}}";
    let fixture = start(vec![
        listing(&[file("id-1", "a.txt", 3, "rev-1")]),
        failure("403 Forbidden", quota),
    ]);
    let error = failed(fixture.bucket.get(Path::new("/a.txt")).await);
    assert_eq!(
        error.to_string(),
        "403 storageQuotaExceeded: The user's Drive storage quota has been exceeded."
    );
    let plain = start(vec![
        listing(&[file("id-1", "a.txt", 3, "rev-1")]),
        reply("400 Bad Request", &[], b"<html>no</html>"),
    ]);
    let other = failed(plain.bucket.get(Path::new("/a.txt")).await);
    assert_eq!(other.to_string(), "400");
}

#[tokio::test(flavor = "current_thread")]
async fn nothing_listening_is_unavailable_without_a_repeated_cause_or_an_address() {
    let dead = {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", listener.local_addr().unwrap())
    };
    let (address, _log) = serve(vec![token_answer()]);
    let config = GoogleDriveConfig::new(ROOT.to_owned(), refresh_credential());
    let (wait, _waited) = recording_wait();
    let bucket = GoogleDriveBucket::at(config, dead.clone(), format!("{address}/token"), wait);
    let error = failed(bucket.head(Path::new("/a.txt")).await);
    assert_eq!(error.kind(), ErrorKind::Unavailable);
    let message = error.to_string();
    let chain: Vec<String> = iter::successors(error.source(), |&cause| cause.source())
        .map(ToString::to_string)
        .collect();
    let repeated = chain.iter().find(|cause| message.contains(cause.as_str()));
    assert!(repeated.is_none(), "{message}: {repeated:?}");
    let port = dead.rsplit(':').next().unwrap();
    for shown in iter::once(&message).chain(chain.iter()) {
        assert!(
            !shown.contains("127.0.0.1") && !shown.contains(port),
            "{shown}"
        );
    }
}

#[test]
fn guarantees_hold_exactly_three_of_the_sixteen() {
    let held = Arc::new(GoogleDriveBucket::new(GoogleDriveConfig::new(
        ROOT.to_owned(),
        refresh_credential(),
    )))
    .guarantees();
    let all = [
        (Guarantee::AppendIsAtomic, false),
        (Guarantee::AppendWritesOnlyNewBytes, false),
        (Guarantee::ConditionalDeleteInOneStep, false),
        (Guarantee::ConditionalWriteInOneStep, false),
        (Guarantee::CreateOnlyWriteInOneStep, false),
        (Guarantee::DroppedWriterKeepsBytes, false),
        (Guarantee::EmptyFoldersExist, true),
        (Guarantee::FailedRenameKeepsDestination, false),
        (Guarantee::FileAndFolderNeverShareAPath, false),
        (Guarantee::FileRenameIsAtomic, true),
        (Guarantee::FolderRenameIsAtomic, true),
        (Guarantee::FuturesNeverWait, false),
        (Guarantee::ParentCheckInOneStep, false),
        (Guarantee::ReadersNeverSeePartialWrites, false),
        (Guarantee::RenameKeepsModificationTime, false),
        (Guarantee::WalkHonorsGitignore, false),
    ];
    for (guarantee, expected) in all {
        assert_eq!(held.contains(guarantee), expected, "{guarantee:?}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_path_that_is_not_absolute_is_invalid_input_and_sends_nothing() {
    for path in ["a.txt", "/../a"] {
        let fixture = start(vec![]);
        let error = failed(fixture.bucket.head(Path::new(path)).await);
        assert_eq!(error.kind(), ErrorKind::InvalidInput, "{path}");
        assert!(fixture.requests().is_empty(), "{path}");
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn a_name_that_is_not_utf8_is_invalid_input() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt as _;

    let fixture = start(vec![]);
    let path = Path::new(OsStr::from_bytes(b"/notes/\xff.md"));
    let error = failed(fixture.bucket.head(path).await);
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(fixture.requests().is_empty());
}

#[test]
fn the_time_parser_pins_google_s_form() {
    use super::parse_time;
    assert_eq!(
        parse_time("2026-12-10T15:38:56.640Z"),
        Some(UNIX_EPOCH + Duration::from_millis(1_796_917_136_640))
    );
    assert_eq!(parse_time("1970-01-01T00:00:00Z"), Some(UNIX_EPOCH));
    assert_eq!(
        parse_time("2024-02-29T00:00:00.5Z"),
        Some(UNIX_EPOCH + Duration::from_millis(1_709_164_800_500))
    );
    assert_eq!(parse_time("1969-12-31T23:59:59Z"), None);
    assert_eq!(parse_time("2026-13-10T15:38:56Z"), None);
    assert_eq!(parse_time("2026-12-10 15:38:56Z"), None);
}

/// The answers of a listing of a file `a.txt`, then its download answered by `download`.
fn download_of_a(download: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    let mut answers = vec![listing(&[file("id-1", "a.txt", 3, "rev-1")])];
    answers.extend(download);
    answers
}

/// How many requests of `fixture` are downloads.
fn downloads(fixture: &Fixture) -> usize {
    fixture
        .requests()
        .iter()
        .filter(|seen| seen.param("alt") == Some("media"))
        .count()
}

/// The whole seconds of each wait of `fixture`.
fn waited_seconds(fixture: &Fixture) -> Vec<u64> {
    fixture
        .waited
        .lock()
        .unwrap()
        .iter()
        .map(Duration::as_secs)
        .collect()
}

#[test]
fn with_max_attempts_sets_the_field_and_debug_prints_it() {
    let default = GoogleDriveConfig::new(ROOT.to_owned(), refresh_credential());
    assert_eq!(default.max_attempts, 1);
    let config = default.with_max_attempts(3);
    assert_eq!(config.max_attempts, 3);
    assert!(format!("{config:?}").contains("max_attempts: 3"));
}

#[tokio::test(flavor = "current_thread")]
async fn get_repeats_a_503_until_it_is_answered() {
    let fixture = start_attempts(
        3,
        download_of_a(vec![
            failure("503 Service Unavailable", "{}"),
            failure("503 Service Unavailable", "{}"),
            reply("200 OK", &[], b"abc"),
        ]),
    );
    let (bytes, _token) = fixture.bucket.get(Path::new("/a.txt")).await.unwrap();
    assert_eq!(bytes, b"abc");
    assert_eq!(downloads(&fixture), 3);
    assert_eq!(waited_seconds(&fixture), [1, 2]);
}

#[tokio::test(flavor = "current_thread")]
async fn get_stops_at_max_attempts_and_is_unavailable() {
    let fixture = start_attempts(
        3,
        download_of_a(vec![
            failure("503 Service Unavailable", "{}"),
            failure("503 Service Unavailable", "{}"),
            failure("503 Service Unavailable", "{}"),
            reply("200 OK", &[], b"abc"),
        ]),
    );
    let error = failed(fixture.bucket.get(Path::new("/a.txt")).await);
    assert_eq!(error.kind(), ErrorKind::Unavailable);
    assert_eq!(downloads(&fixture), 3);
    assert_eq!(waited_seconds(&fixture), [1, 2]);
}

#[tokio::test(flavor = "current_thread")]
async fn zero_attempts_and_the_default_send_a_request_once() {
    for attempts in [0, 1] {
        let fixture = start_attempts(
            attempts,
            download_of_a(vec![
                failure("503 Service Unavailable", "{}"),
                reply("200 OK", &[], b"abc"),
            ]),
        );
        let error = failed(fixture.bucket.get(Path::new("/a.txt")).await);
        assert_eq!(error.kind(), ErrorKind::Unavailable, "{attempts}");
        assert_eq!(downloads(&fixture), 1, "{attempts}");
        assert!(fixture.waited.lock().unwrap().is_empty(), "{attempts}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn each_answer_that_repeats_is_repeated() {
    let rate = |reason: &str| {
        (
            "403 Forbidden",
            format!("{{\"error\":{{\"errors\":[{{\"reason\":\"{reason}\"}}],\"message\":\"m\"}}}}"),
        )
    };
    let cases = [
        rate("rateLimitExceeded"),
        rate("userRateLimitExceeded"),
        ("429 Too Many Requests", "{}".to_owned()),
        ("500 Internal Server Error", "{}".to_owned()),
        ("502 Bad Gateway", "{}".to_owned()),
        ("503 Service Unavailable", "{}".to_owned()),
        ("504 Gateway Timeout", "{}".to_owned()),
    ];
    for (status, body) in cases {
        let fixture = start_attempts(
            2,
            download_of_a(vec![failure(status, &body), reply("200 OK", &[], b"abc")]),
        );
        let (bytes, _token) = fixture.bucket.get(Path::new("/a.txt")).await.unwrap();
        assert_eq!(bytes, b"abc", "{status} {body}");
        assert_eq!(downloads(&fixture), 2, "{status} {body}");
        assert_eq!(waited_seconds(&fixture), [1], "{status} {body}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn no_answer_is_repeated() {
    let fixture = start_attempts(
        2,
        download_of_a(vec![Vec::new(), reply("200 OK", &[], b"abc")]),
    );
    let (bytes, _token) = fixture.bucket.get(Path::new("/a.txt")).await.unwrap();
    assert_eq!(bytes, b"abc");
    assert_eq!(downloads(&fixture), 2);
    assert_eq!(waited_seconds(&fixture), [1]);
}

#[tokio::test(flavor = "current_thread")]
async fn a_refusal_is_not_repeated() {
    let permission =
        r#"{"error":{"errors":[{"reason":"insufficientFilePermissions"}],"message":"m"}}"#;
    let cases = [
        ("403 Forbidden", permission, ErrorKind::PermissionDenied),
        ("404 Not Found", "{}", ErrorKind::NotFound),
        ("400 Bad Request", "{}", ErrorKind::Other),
    ];
    for (status, body, kind) in cases {
        let fixture = start_attempts(
            3,
            download_of_a(vec![failure(status, body), reply("200 OK", &[], b"abc")]),
        );
        let error = failed(fixture.bucket.get(Path::new("/a.txt")).await);
        assert_eq!(error.kind(), kind, "{status}");
        assert_eq!(downloads(&fixture), 1, "{status}");
        assert!(fixture.waited.lock().unwrap().is_empty(), "{status}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn the_waits_double_to_thirty_two_seconds_with_a_part_below_one_second() {
    let mut downloads_answered = vec![failure("503 Service Unavailable", "{}"); 7];
    downloads_answered.push(reply("200 OK", &[], b"abc"));
    let fixture = start_attempts(8, download_of_a(downloads_answered));
    fixture.bucket.get(Path::new("/a.txt")).await.unwrap();
    let waits = fixture.waited.lock().unwrap().clone();
    assert_eq!(waits.len(), 7);
    for (wait, seconds) in waits.iter().zip([1_u64, 2, 4, 8, 16, 32, 32]) {
        assert_eq!(wait.as_secs(), seconds);
        assert!(wait.subsec_millis() < 1000);
    }
}

#[test]
fn backoff_stays_at_thirty_two_seconds_for_any_repeat() {
    for repeat in [0, 1, 6, 7, 64, 65, u32::MAX] {
        let wait = backoff(repeat);
        let expected = if repeat <= 1 {
            1
        } else {
            1_u64 << repeat.min(6).saturating_sub(1)
        };
        assert_eq!(wait.as_secs(), expected, "{repeat}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_token_request_answered_503_is_repeated_and_a_refusal_is_not() {
    let fixture = start_with_attempts(
        refresh_credential(),
        2,
        vec![
            failure("503 Service Unavailable", "{}"),
            token_answer(),
            listing(&[file("id-1", "a.txt", 3, "rev-1")]),
        ],
    );
    fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    assert_eq!(
        fixture.targets(),
        ["POST /token", "POST /token", "GET /drive/v3/files"]
    );
    assert_eq!(waited_seconds(&fixture), [1]);

    let refused = start_with_attempts(
        refresh_credential(),
        2,
        vec![
            failure("400 Bad Request", r#"{"error":"invalid_grant"}"#),
            token_answer(),
        ],
    );
    let error = failed(refused.bucket.head(Path::new("/a.txt")).await);
    assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    assert_eq!(refused.targets(), ["POST /token"]);
    assert!(refused.waited.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn a_401_renewal_does_not_use_up_an_attempt() {
    let fixture = start(vec![
        failure("401 Unauthorized", "{}"),
        ok(&json!({"access_token": "tok-2"})),
        listing(&[file("id-1", "a.txt", 3, "rev-1")]),
    ]);
    fixture.bucket.head(Path::new("/a.txt")).await.unwrap();
    assert_eq!(fixture.requests().len(), 4);
    assert!(fixture.waited.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn a_session_put_answered_503_is_sent_again_with_the_same_body() {
    let bytes = vec![b'x'; 5_000_001];
    let (address, log) = serve(vec![
        failure("503 Service Unavailable", "{}"),
        ok(&file("id-2", "big.bin", 5_000_001, "rev-9")),
    ]);
    let session = format!("{address}/session/abc");
    let fixture = start_with_attempts(
        refresh_credential(),
        2,
        vec![
            token_answer(),
            listing(&[]),
            reply("200 OK", &[("Location", &session)], b""),
        ],
    );
    let token = fixture
        .bucket
        .put(Path::new("/big.bin"), &bytes, &Condition::None)
        .await
        .unwrap();
    assert_eq!(token.as_str(), "rev-9");
    let sent = log.lock().unwrap().clone();
    assert_eq!(sent.len(), 2);
    assert!(sent.iter().all(|seen| seen.target() == "PUT /session/abc"));
    assert!(sent.iter().all(|seen| seen.body == bytes));
    let opened = fixture
        .requests()
        .iter()
        .filter(|seen| seen.target() == "POST /upload/drive/v3/files")
        .count();
    assert_eq!(opened, 1);
    assert_eq!(waited_seconds(&fixture), [1]);
}

#[tokio::test(flavor = "current_thread")]
async fn a_token_endpoint_answering_503_every_time_gets_max_attempts_requests() {
    let fixture = start_with_attempts(
        refresh_credential(),
        3,
        vec![failure("503 Service Unavailable", "{}"); 9],
    );
    let error = failed(fixture.bucket.head(Path::new("/a.txt")).await);
    assert_eq!(error.kind(), ErrorKind::Unavailable);
    assert_eq!(fixture.targets(), ["POST /token"; 3]);
    assert_eq!(waited_seconds(&fixture), [1, 2]);
}

/// The answer to a request that creates or moves an item.
fn made(id: &str) -> Vec<u8> {
    ok(&json!({"id": id}))
}

/// The answer to a delete.
fn removed() -> Vec<u8> {
    reply("204 No Content", &[], b"")
}

/// A Google Docs document as a listing shows it.
fn document(id: &str, name: &str) -> Value {
    json!({
        "id": id,
        "name": name,
        "mimeType": "application/vnd.google-apps.document",
        "createdTime": "2026-12-10T15:38:56.640Z",
        "modifiedTime": "2026-12-10T15:38:56.640Z",
    })
}

/// The body of `seen` as JSON.
fn body_of(seen: &Seen) -> Value {
    serde_json::from_slice(&seen.body).unwrap()
}

/// The requests after the token request and the listings.
fn changes(fixture: &Fixture) -> Vec<Seen> {
    fixture
        .requests()
        .into_iter()
        .filter(|seen| seen.method != "GET" && seen.path != "/token")
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn create_folder_lists_each_name_then_creates_each_missing_level() {
    let fixture = start(vec![
        listing(&[folder("a-id", "a")]),
        listing(&[]),
        made("b-id"),
        made("c-id"),
    ]);
    fixture
        .bucket
        .create_folder(Path::new("/a/b/c"))
        .await
        .unwrap();
    let seen = fixture.requests();
    assert_eq!(seen.len(), 5);
    assert_listing(nth(&seen, 1), &by_name(ROOT, "a"));
    assert_listing(nth(&seen, 2), &by_name("a-id", "b"));
    let first = nth(&seen, 3);
    assert_eq!(first.target(), "POST /drive/v3/files");
    assert_eq!(first.param("supportsAllDrives"), Some("true"));
    assert_eq!(first.authorization.as_deref(), Some("Bearer tok-1"));
    assert_eq!(
        body_of(first),
        json!({
            "name": "b",
            "mimeType": "application/vnd.google-apps.folder",
            "parents": ["a-id"],
        })
    );
    let second = nth(&seen, 4);
    assert_eq!(second.target(), "POST /drive/v3/files");
    assert_eq!(
        body_of(second),
        json!({
            "name": "c",
            "mimeType": "application/vnd.google-apps.folder",
            "parents": ["b-id"],
        })
    );
}

#[tokio::test(flavor = "current_thread")]
async fn create_folder_of_an_existing_folder_or_the_root_sends_no_create() {
    let fixture = start(vec![
        listing(&[folder("a-id", "a")]),
        listing(&[folder("b-id", "b")]),
    ]);
    fixture
        .bucket
        .create_folder(Path::new("/a/b"))
        .await
        .unwrap();
    assert_eq!(fixture.requests().len(), 3);
    assert!(changes(&fixture).is_empty());
    let at_root = start(vec![]);
    at_root.bucket.create_folder(Path::new("/")).await.unwrap();
    assert!(at_root.requests().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn create_folder_over_a_file_is_refused_with_no_create() {
    let fixture = start(vec![listing(&[file("f-id", "a", 1, "rev-1")])]);
    let error = failed(fixture.bucket.create_folder(Path::new("/a")).await);
    assert_eq!(error.kind(), ErrorKind::AlreadyExists);
    assert!(changes(&fixture).is_empty());
    let below = start(vec![listing(&[file("f-id", "a", 1, "rev-1")])]);
    let refused = failed(below.bucket.create_folder(Path::new("/a/b")).await);
    assert_eq!(refused.kind(), ErrorKind::NotADirectory);
    assert!(changes(&below).is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn create_folder_of_a_name_a_document_holds_creates_the_folder() {
    let fixture = start(vec![listing(&[document("d-id", "a")]), made("a-id")]);
    fixture.bucket.create_folder(Path::new("/a")).await.unwrap();
    assert_eq!(changes(&fixture).len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn remove_folder_sends_one_delete_and_no_listing_of_what_it_holds() {
    let fixture = start(vec![listing(&[folder("d-id", "d")]), removed()]);
    fixture.bucket.remove_folder(Path::new("/d")).await.unwrap();
    let seen = fixture.requests();
    assert_eq!(seen.len(), 3);
    assert_listing(nth(&seen, 1), &by_name(ROOT, "d"));
    let removal = nth(&seen, 2);
    assert_eq!(removal.target(), "DELETE /drive/v3/files/d-id");
    assert_eq!(removal.param("supportsAllDrives"), Some("true"));
    assert_eq!(removal.authorization.as_deref(), Some("Bearer tok-1"));
}

#[tokio::test(flavor = "current_thread")]
async fn remove_folder_answers_the_wrong_kinds_with_no_delete() {
    let cases = [
        ("/d", vec![listing(&[])], ErrorKind::NotFound),
        (
            "/f",
            vec![listing(&[file("f-id", "f", 1, "rev-1")])],
            ErrorKind::NotADirectory,
        ),
        (
            "/f/x",
            vec![listing(&[file("f-id", "f", 1, "rev-1")])],
            ErrorKind::NotADirectory,
        ),
    ];
    for (path, answers, kind) in cases {
        let fixture = start(answers);
        let error = failed(fixture.bucket.remove_folder(Path::new(path)).await);
        assert_eq!(error.kind(), kind, "{path}");
        assert!(changes(&fixture).is_empty(), "{path}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn remove_folder_of_the_root_deletes_every_entry_and_not_the_root() {
    let fixture = start(vec![
        listing(&[
            file("a-id", "a.txt", 1, "rev-1"),
            document("d-id", "doc"),
            file("x-id", "x/y.txt", 1, "rev-2"),
        ]),
        removed(),
        removed(),
        removed(),
    ]);
    fixture.bucket.remove_folder(Path::new("/")).await.unwrap();
    let seen = fixture.requests();
    assert_eq!(seen.len(), 5);
    assert_eq!(
        nth(&seen, 1).param("q"),
        Some("'root-1' in parents and trashed = false")
    );
    let targets = fixture.targets();
    assert_eq!(
        targets.iter().skip(2).collect::<Vec<_>>(),
        [
            "DELETE /drive/v3/files/a-id",
            "DELETE /drive/v3/files/d-id",
            "DELETE /drive/v3/files/x-id",
        ]
    );
    let empty = start(vec![listing(&[])]);
    empty.bucket.remove_folder(Path::new("/")).await.unwrap();
    assert_eq!(empty.requests().len(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn rename_of_a_file_to_another_folder_is_one_patch_with_both_parents() {
    let fixture = start(vec![
        listing(&[folder("p-id", "p")]),
        listing(&[file("f-id", "a.txt", 1, "rev-1")]),
        listing(&[folder("q-id", "q")]),
        listing(&[]),
        made("f-id"),
    ]);
    fixture
        .bucket
        .rename(Path::new("/p/a.txt"), Path::new("/q/b.txt"))
        .await
        .unwrap();
    let seen = fixture.requests();
    assert_eq!(seen.len(), 6);
    let patch = nth(&seen, 5);
    assert_eq!(patch.target(), "PATCH /drive/v3/files/f-id");
    assert_eq!(patch.param("addParents"), Some("q-id"));
    assert_eq!(patch.param("removeParents"), Some("p-id"));
    assert_eq!(patch.param("supportsAllDrives"), Some("true"));
    assert_eq!(patch.authorization.as_deref(), Some("Bearer tok-1"));
    assert_eq!(body_of(patch), json!({"name": "b.txt"}));
    assert_eq!(changes(&fixture).len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn rename_inside_one_folder_leaves_the_parent_parameters_out() {
    let fixture = start(vec![
        listing(&[file("f-id", "a.txt", 1, "rev-1")]),
        listing(&[]),
        made("f-id"),
    ]);
    fixture
        .bucket
        .rename(Path::new("/a.txt"), Path::new("/b.txt"))
        .await
        .unwrap();
    let patch = fixture.requests().pop().unwrap();
    assert_eq!(patch.target(), "PATCH /drive/v3/files/f-id");
    assert_eq!(patch.param("addParents"), None);
    assert_eq!(patch.param("removeParents"), None);
    assert_eq!(body_of(&patch), json!({"name": "b.txt"}));
}

#[tokio::test(flavor = "current_thread")]
async fn rename_of_a_file_over_a_file_patches_then_deletes_the_old_destination() {
    let fixture = start(vec![
        listing(&[file("f-id", "a.txt", 1, "rev-1")]),
        listing(&[file("old-id", "b.txt", 2, "rev-2")]),
        made("f-id"),
        removed(),
    ]);
    fixture
        .bucket
        .rename(Path::new("/a.txt"), Path::new("/b.txt"))
        .await
        .unwrap();
    let sent: Vec<String> = changes(&fixture).iter().map(Seen::target).collect();
    assert_eq!(
        sent,
        [
            "PATCH /drive/v3/files/f-id",
            "DELETE /drive/v3/files/old-id"
        ]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn rename_of_a_folder_is_one_patch_and_no_request_for_what_it_holds() {
    let fixture = start(vec![
        listing(&[folder("t-id", "t")]),
        listing(&[]),
        made("t-id"),
    ]);
    fixture
        .bucket
        .rename(Path::new("/t"), Path::new("/u"))
        .await
        .unwrap();
    let seen = fixture.requests();
    assert_eq!(seen.len(), 4);
    assert_eq!(nth(&seen, 3).target(), "PATCH /drive/v3/files/t-id");
}

#[tokio::test(flavor = "current_thread")]
async fn rename_of_a_folder_over_an_empty_folder_patches_then_deletes_it() {
    let fixture = start(vec![
        listing(&[folder("t-id", "t")]),
        listing(&[folder("u-id", "u")]),
        listing(&[]),
        made("t-id"),
        removed(),
    ]);
    fixture
        .bucket
        .rename(Path::new("/t"), Path::new("/u"))
        .await
        .unwrap();
    let sent: Vec<String> = changes(&fixture).iter().map(Seen::target).collect();
    assert_eq!(
        sent,
        ["PATCH /drive/v3/files/t-id", "DELETE /drive/v3/files/u-id"]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn rename_refusals_have_their_kind_and_send_no_patch() {
    let stored = || listing(&[file("f-id", "f", 1, "rev-1")]);
    let cases: Vec<(&str, &str, Vec<Vec<u8>>, ErrorKind)> = vec![
        ("/a", "/b", vec![listing(&[])], ErrorKind::NotFound),
        ("/f/x", "/b", vec![stored()], ErrorKind::NotADirectory),
        (
            "/f",
            "/d",
            vec![stored(), listing(&[folder("d-id", "d")])],
            ErrorKind::IsADirectory,
        ),
        (
            "/d",
            "/f",
            vec![listing(&[folder("d-id", "d")]), stored()],
            ErrorKind::NotADirectory,
        ),
        (
            "/f",
            "/g/x",
            vec![stored(), listing(&[file("g-id", "g", 1, "rev-2")])],
            ErrorKind::NotADirectory,
        ),
        (
            "/f",
            "/g/x",
            vec![stored(), listing(&[])],
            ErrorKind::NotFound,
        ),
        (
            "/t",
            "/t/inside",
            vec![
                listing(&[folder("t-id", "t")]),
                listing(&[folder("t-id", "t")]),
                listing(&[]),
            ],
            ErrorKind::InvalidInput,
        ),
        ("/", "/b", vec![], ErrorKind::InvalidInput),
        (
            "/t",
            "/u",
            vec![
                listing(&[folder("t-id", "t")]),
                listing(&[folder("u-id", "u")]),
                listing(&[file("e-id", "e", 1, "rev-3")]),
            ],
            ErrorKind::AlreadyExists,
        ),
        (
            "/t",
            "/u",
            vec![
                listing(&[folder("t-id", "t")]),
                listing(&[folder("u-id", "u")]),
                listing(&[document("d-id", "doc")]),
            ],
            ErrorKind::AlreadyExists,
        ),
        ("/f", "/", vec![stored()], ErrorKind::IsADirectory),
        (
            "/t",
            "/",
            vec![listing(&[folder("t-id", "t")])],
            ErrorKind::NotFound,
        ),
    ];
    for (from, to, answers, kind) in cases {
        let fixture = start(answers);
        let error = failed(fixture.bucket.rename(Path::new(from), Path::new(to)).await);
        assert_eq!(error.kind(), kind, "{from} to {to}");
        assert!(changes(&fixture).is_empty(), "{from} to {to}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn rename_with_equal_paths_is_ok_after_the_walk_of_the_source() {
    let fixture = start(vec![listing(&[file("f-id", "a.txt", 1, "rev-1")])]);
    fixture
        .bucket
        .rename(Path::new("/a.txt"), Path::new("/./a.txt"))
        .await
        .unwrap();
    assert_eq!(fixture.requests().len(), 2);
    assert!(changes(&fixture).is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn copy_is_one_post_to_the_copy_endpoint_and_answers_the_size() {
    let fixture = start(vec![
        listing(&[file("f-id", "a.txt", 8, "rev-1")]),
        listing(&[]),
        made("c-id"),
    ]);
    let size = fixture
        .bucket
        .copy(Path::new("/a.txt"), Path::new("/c.txt"))
        .await
        .unwrap();
    assert_eq!(size, 8);
    let seen = fixture.requests();
    assert_eq!(seen.len(), 4);
    let post = nth(&seen, 3);
    assert_eq!(post.target(), "POST /drive/v3/files/f-id/copy");
    assert_eq!(post.param("supportsAllDrives"), Some("true"));
    assert_eq!(post.authorization.as_deref(), Some("Bearer tok-1"));
    assert_eq!(body_of(post), json!({"name": "c.txt", "parents": [ROOT]}));
}

#[tokio::test(flavor = "current_thread")]
async fn copy_over_a_file_posts_then_deletes_the_old_one() {
    let fixture = start(vec![
        listing(&[file("f-id", "a.txt", 8, "rev-1")]),
        listing(&[file("old-id", "c.txt", 2, "rev-2")]),
        made("c-id"),
        removed(),
    ]);
    fixture
        .bucket
        .copy(Path::new("/a.txt"), Path::new("/c.txt"))
        .await
        .unwrap();
    let sent: Vec<String> = changes(&fixture).iter().map(Seen::target).collect();
    assert_eq!(
        sent,
        [
            "POST /drive/v3/files/f-id/copy",
            "DELETE /drive/v3/files/old-id"
        ]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn copy_refusals_have_their_kind_and_send_no_post() {
    let stored = || listing(&[file("f-id", "f", 1, "rev-1")]);
    let cases: Vec<(&str, &str, Vec<Vec<u8>>, ErrorKind)> = vec![
        ("/a", "/b", vec![listing(&[])], ErrorKind::NotFound),
        (
            "/d",
            "/b",
            vec![listing(&[folder("d-id", "d")])],
            ErrorKind::InvalidInput,
        ),
        ("/", "/b", vec![], ErrorKind::InvalidInput),
        ("/f/x", "/b", vec![stored()], ErrorKind::NotADirectory),
        (
            "/f",
            "/p/x",
            vec![stored(), listing(&[])],
            ErrorKind::NotFound,
        ),
        (
            "/f",
            "/d",
            vec![stored(), listing(&[folder("d-id", "d")])],
            ErrorKind::IsADirectory,
        ),
        ("/f", "/", vec![stored()], ErrorKind::IsADirectory),
        (
            "/f",
            "/g/x",
            vec![stored(), listing(&[file("g-id", "g", 1, "rev-2")])],
            ErrorKind::NotADirectory,
        ),
    ];
    for (from, to, answers, kind) in cases {
        let fixture = start(answers);
        let error = failed(fixture.bucket.copy(Path::new(from), Path::new(to)).await);
        assert_eq!(error.kind(), kind, "{from} to {to}");
        assert!(changes(&fixture).is_empty(), "{from} to {to}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn copy_of_a_file_onto_itself_answers_its_size_and_sends_no_post() {
    let stored = file("f-id", "a.txt", 5, "rev-1");
    let fixture = start(vec![listing(slice::from_ref(&stored)), listing(&[stored])]);
    let size = fixture
        .bucket
        .copy(Path::new("/a.txt"), Path::new("/a.txt"))
        .await
        .unwrap();
    assert_eq!(size, 5);
    assert!(changes(&fixture).is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn reachable_reads_the_root_folder_once() {
    let fixture = start(vec![ok(
        &json!({"mimeType": "application/vnd.google-apps.folder"}),
    )]);
    fixture.bucket.reachable().await.unwrap();
    let seen = fixture.requests();
    assert_eq!(seen.len(), 2);
    let read = nth(&seen, 1);
    assert_eq!(read.target(), "GET /drive/v3/files/root-1");
    assert_eq!(read.param("fields"), Some("mimeType"));
    assert_eq!(read.param("supportsAllDrives"), Some("true"));
    assert_eq!(read.authorization.as_deref(), Some("Bearer tok-1"));
}

#[tokio::test(flavor = "current_thread")]
async fn reachable_answers_each_outcome_with_its_kind() {
    let cases = [
        (
            ok(&json!({"mimeType": "application/pdf"})),
            ErrorKind::NotADirectory,
        ),
        (failure("404 Not Found", "{}"), ErrorKind::NotFound),
        (
            failure(
                "403 Forbidden",
                r#"{"error":{"errors":[{"reason":"insufficientFilePermissions"}],"message":"no"}}"#,
            ),
            ErrorKind::PermissionDenied,
        ),
    ];
    for (answer, kind) in cases {
        let fixture = start(vec![answer]);
        let error = failed(fixture.bucket.reachable().await);
        assert_eq!(error.kind(), kind);
    }
    let dead = {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", listener.local_addr().unwrap())
    };
    let (address, _log) = serve(vec![token_answer()]);
    let config = GoogleDriveConfig::new(ROOT.to_owned(), refresh_credential());
    let (wait, _waited) = recording_wait();
    let bucket = GoogleDriveBucket::at(config, dead, format!("{address}/token"), wait);
    assert_eq!(
        failed(bucket.reachable().await).kind(),
        ErrorKind::Unavailable
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_patch_answered_503_then_200_is_sent_twice() {
    let fixture = start_attempts(
        2,
        vec![
            listing(&[file("f-id", "a.txt", 1, "rev-1")]),
            listing(&[]),
            failure("503 Service Unavailable", "{}"),
            made("f-id"),
        ],
    );
    fixture
        .bucket
        .rename(Path::new("/a.txt"), Path::new("/b.txt"))
        .await
        .unwrap();
    let patches = fixture
        .requests()
        .iter()
        .filter(|seen| seen.method == "PATCH")
        .count();
    assert_eq!(patches, 2);
}

#[tokio::test(flavor = "current_thread")]
async fn no_request_of_these_calls_sets_trashed_and_each_carries_the_shared_drive_flag() {
    let fixture = start(vec![
        listing(&[folder("p-id", "p")]),
        listing(&[file("f-id", "a.txt", 1, "rev-1")]),
        listing(&[]),
        made("f-id"),
        listing(&[file("x-id", "x.txt", 1, "rev-9")]),
        removed(),
        ok(&json!({"mimeType": "application/vnd.google-apps.folder"})),
    ]);
    fixture
        .bucket
        .rename(Path::new("/p/a.txt"), Path::new("/b.txt"))
        .await
        .unwrap();
    fixture.bucket.remove_folder(Path::new("/")).await.unwrap();
    fixture.bucket.reachable().await.unwrap();
    for seen in fixture
        .requests()
        .iter()
        .filter(|seen| seen.path != "/token")
    {
        assert_eq!(
            seen.param("supportsAllDrives"),
            Some("true"),
            "{}",
            seen.target()
        );
        assert_eq!(seen.authorization.as_deref(), Some("Bearer tok-1"));
        assert!(!seen.body.windows(7).any(|window| window == b"trashed"));
        assert!(seen.query.iter().all(|pair| pair.0 != "trashed"));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn append_still_reads_then_writes_the_file_whole() {
    let fixture = start(vec![
        listing(&[file("f-id", "a.txt", 3, "rev-1")]),
        reply("200 OK", &[], b"abc"),
        listing(&[file("f-id", "a.txt", 3, "rev-1")]),
        ok(&file("f-id", "a.txt", 5, "rev-2")),
    ]);
    fixture
        .bucket
        .append(Path::new("/a.txt"), b"de")
        .await
        .unwrap();
    let targets = fixture.targets();
    assert!(
        targets.contains(&"GET /drive/v3/files/f-id".to_owned()),
        "{targets:?}"
    );
    assert!(
        targets.contains(&"PATCH /upload/drive/v3/files/f-id".to_owned()),
        "{targets:?}"
    );
}

/// `length` bytes that differ from place to place.
fn pattern(length: usize) -> Vec<u8> {
    (0..=250_u8).cycle().take(length).collect()
}

/// The answer of a session that holds a piece and wants more, with the `Range` header `range`.
fn more(range: Option<&str>) -> Vec<u8> {
    let headers: Vec<(&str, &str)> = range.map(|held| ("Range", held)).into_iter().collect();
    reply("308 Permanent Redirect", &headers, b"")
}

/// The answer that opens a session at `location`.
fn opened(location: &str) -> Vec<u8> {
    reply("200 OK", &[("Location", location)], b"")
}

/// A server standing for the upload session, and the session's address.
fn session_server(answers: Vec<Vec<u8>>) -> (String, Arc<Mutex<Vec<Seen>>>) {
    let (address, log) = serve(answers);
    (format!("{address}/session/abc"), log)
}

/// The requests of `log`.
fn recorded(log: &Mutex<Vec<Seen>>) -> Vec<Seen> {
    log.lock().unwrap().clone()
}

/// The `Content-Range` of each request of `log`.
fn ranges(log: &Mutex<Vec<Seen>>) -> Vec<String> {
    recorded(log)
        .iter()
        .map(|seen| seen.content_range.clone().unwrap())
        .collect()
}

/// The file the pieces of `log` assemble, each placed by its `Content-Range`.
fn assembled(log: &Mutex<Vec<Seen>>) -> Vec<u8> {
    let mut file = Vec::new();
    for seen in recorded(log) {
        let range = seen.content_range.unwrap();
        let first: usize = range
            .strip_prefix("bytes ")
            .unwrap()
            .split('-')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let end = first.saturating_add(seen.body.len());
        if file.len() < end {
            file.resize(end, 0);
        }
        file.splice(first..end, seen.body);
    }
    file
}

/// The kind of the storage error inside `error`.
fn kind_of(error: &io::Error) -> ErrorKind {
    error
        .get_ref()
        .unwrap()
        .downcast_ref::<StorageError>()
        .unwrap()
        .kind()
}

/// A writer to `path` over `fixture`.
async fn writer_at<'bucket>(
    fixture: &'bucket Fixture,
    path: &str,
    condition: Condition,
) -> Writer<'bucket> {
    fixture
        .bucket
        .write_stream(Path::new(path), condition)
        .await
        .unwrap()
}

/// How many requests of `fixture` are listings.
fn listings(fixture: &Fixture) -> usize {
    fixture
        .targets()
        .iter()
        .filter(|target| *target == "GET /drive/v3/files")
        .count()
}

/// The answers of the API for a new file at the root: the token, the listing of the name, the
/// session's opening, and `more` for the listing before the last request.
fn api_for_new(location: &str, more_answers: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    let mut answers = vec![token_answer(), listing(&[]), opened(location)];
    answers.extend(more_answers);
    answers
}

#[tokio::test(flavor = "current_thread")]
async fn read_stream_sends_the_walk_and_one_download_with_no_range() {
    let fixture = start(vec![
        listing(&[file("id-1", "a.bin", 300_000, "rev-1")]),
        reply("200 OK", &[], &pattern(300_000)),
    ]);
    let mut reader = fixture
        .bucket
        .read_stream(Path::new("/a.bin"))
        .await
        .unwrap();
    let mut bytes: Vec<u8> = Vec::new();
    let mut buffer = vec![0_u8; 64 * 1024];
    loop {
        let read = reader.read(&mut buffer).await.unwrap();
        if read == 0 {
            break;
        }
        bytes.extend(buffer.iter().take(read));
    }
    assert_eq!(bytes, pattern(300_000));
    assert_eq!(
        fixture.targets(),
        [
            "POST /token",
            "GET /drive/v3/files",
            "GET /drive/v3/files/id-1"
        ]
    );
    let seen = fixture.requests();
    let download = nth(&seen, 2);
    assert_eq!(download.param("alt"), Some("media"));
    assert_eq!(download.range, None);
}

#[tokio::test(flavor = "current_thread")]
async fn read_stream_of_an_empty_file_gives_zero_at_once() {
    let fixture = start(vec![
        listing(&[file("id-1", "a.bin", 0, "rev-1")]),
        reply("200 OK", &[], b""),
    ]);
    let mut reader = fixture
        .bucket
        .read_stream(Path::new("/a.bin"))
        .await
        .unwrap();
    let mut buffer = [0_u8; 16];
    assert_eq!(reader.read(&mut buffer).await.unwrap(), 0);
    assert_eq!(reader.read(&mut buffer).await.unwrap(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn read_stream_answers_the_wrong_kinds_with_no_download() {
    let cases: Vec<(&str, Vec<Vec<u8>>, ErrorKind)> = vec![
        (
            "/d",
            vec![listing(&[folder("id-1", "d")])],
            ErrorKind::IsADirectory,
        ),
        ("/", vec![], ErrorKind::IsADirectory),
        (
            "/f/x",
            vec![listing(&[file("id-1", "f", 1, "rev-1")])],
            ErrorKind::NotADirectory,
        ),
        ("/nothing", vec![listing(&[])], ErrorKind::NotFound),
    ];
    for (path, answers, kind) in cases {
        let fixture = start(answers);
        let error = failed(fixture.bucket.read_stream(Path::new(path)).await);
        assert_eq!(error.kind(), kind, "{path}");
        assert_eq!(downloads(&fixture), 0, "{path}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_download_answered_503_then_200_is_sent_twice() {
    let fixture = start_attempts(
        2,
        vec![
            listing(&[file("id-1", "a.bin", 3, "rev-1")]),
            failure("503 Service Unavailable", "{}"),
            reply("200 OK", &[], b"abc"),
        ],
    );
    let mut reader = fixture
        .bucket
        .read_stream(Path::new("/a.bin"))
        .await
        .unwrap();
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes).await.unwrap();
    assert_eq!(bytes, b"abc");
    assert_eq!(downloads(&fixture), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn creating_a_writer_sends_nothing_and_a_relative_path_is_invalid_input() {
    let fixture = start(vec![]);
    let writer = writer_at(&fixture, "/a.bin", Condition::Absent).await;
    drop(writer);
    assert_eq!(fixture.targets().len(), 0);
    let error = failed(
        fixture
            .bucket
            .write_stream(Path::new("a.bin"), Condition::None)
            .await,
    );
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}

#[tokio::test(flavor = "current_thread")]
async fn a_small_stream_is_stored_by_the_requests_of_put() {
    let fixture = start(vec![listing(&[]), ok(&file("id-2", "a.bin", 3, "rev-1"))]);
    let mut writer = writer_at(&fixture, "/a.bin", Condition::Absent).await;
    writer.write_all(b"abc").await.unwrap();
    writer.close().await.unwrap();
    assert_eq!(
        fixture.targets(),
        [
            "POST /token",
            "GET /drive/v3/files",
            "POST /upload/drive/v3/files"
        ]
    );
    let seen = fixture.requests();
    assert_eq!(nth(&seen, 2).param("uploadType"), Some("multipart"));
}

#[tokio::test(flavor = "current_thread")]
async fn a_stream_of_exactly_one_piece_is_stored_by_put_at_close() {
    let (location, log) = session_server(vec![ok(&file("id-2", "a.bin", 1, "rev-1"))]);
    let fixture = start_with(refresh_credential(), api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::Absent).await;
    writer.write_all(&pattern(PIECE)).await.unwrap();
    assert!(fixture.targets().len() <= 1);
    assert!(recorded(&log).is_empty());
    writer.close().await.unwrap();
    assert_eq!(listings(&fixture), 1);
    let sent = recorded(&log);
    assert_eq!(sent.len(), 1);
    let only = nth(&sent, 0);
    assert_eq!(only.content_range, None);
    assert_eq!(only.body.len(), PIECE);
}

#[tokio::test(flavor = "current_thread")]
async fn a_stream_of_twenty_mebibytes_opens_a_session_and_sends_two_pieces_and_the_last() {
    let data = pattern(20 * 1024 * 1024);
    let (location, log) = session_server(vec![
        more(Some("bytes=0-8388607")),
        more(Some("bytes=0-16777215")),
        ok(&file("id-2", "a.bin", 20_971_520, "rev-1")),
    ]);
    let fixture = start_with(
        refresh_credential(),
        api_for_new(&location, vec![listing(&[])]),
    );
    let mut writer = writer_at(&fixture, "/a.bin", Condition::Absent).await;
    for chunk in data.chunks(3 * 1024 * 1024) {
        writer.write_all(chunk).await.unwrap();
    }
    writer.close().await.unwrap();
    assert_eq!(
        fixture.targets(),
        [
            "POST /token",
            "GET /drive/v3/files",
            "POST /upload/drive/v3/files",
            "GET /drive/v3/files"
        ]
    );
    let seen = fixture.requests();
    let open = nth(&seen, 2);
    assert_eq!(open.param("uploadType"), Some("resumable"));
    assert_eq!(
        String::from_utf8(open.body.clone()).unwrap(),
        "{\"name\":\"a.bin\",\"parents\":[\"root-1\"]}"
    );
    assert_listing(nth(&seen, 3), &by_name(ROOT, "a.bin"));
    assert_eq!(
        ranges(&log),
        [
            "bytes 0-8388607/*",
            "bytes 8388608-16777215/*",
            "bytes 16777216-20971519/20971520"
        ]
    );
    let sent = recorded(&log);
    assert!(sent.iter().all(|item| item.authorization.is_none()));
    assert!(sent.iter().all(|item| item.method == "PUT"));
    assert!(sent.iter().all(|item| item.body.len() <= PIECE));
    assert_eq!(assembled(&log), data);
}

#[tokio::test(flavor = "current_thread")]
async fn sixteen_mebibytes_send_one_piece_and_the_rest_at_close() {
    let data = pattern(2 * PIECE);
    let (location, log) = session_server(vec![
        more(Some("bytes=0-8388607")),
        ok(&file("id-2", "a.bin", 1, "rev-1")),
    ]);
    let fixture = start_with(refresh_credential(), api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    writer.write_all(&data).await.unwrap();
    assert_eq!(ranges(&log), ["bytes 0-8388607/*"]);
    writer.close().await.unwrap();
    assert_eq!(
        ranges(&log),
        ["bytes 0-8388607/*", "bytes 8388608-16777215/16777216"]
    );
    assert_eq!(assembled(&log), data);
}

#[tokio::test(flavor = "current_thread")]
async fn a_write_of_no_bytes_after_whole_pieces_makes_the_last_request_empty() {
    let data = pattern(2 * PIECE);
    let (location, log) = session_server(vec![
        more(Some("bytes=0-8388607")),
        more(Some("bytes=0-16777215")),
        ok(&file("id-2", "a.bin", 1, "rev-1")),
    ]);
    let fixture = start_with(refresh_credential(), api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    writer.write_all(&data).await.unwrap();
    assert_eq!(writer.write(&[]).await.unwrap(), 0);
    writer.close().await.unwrap();
    assert_eq!(
        ranges(&log),
        [
            "bytes 0-8388607/*",
            "bytes 8388608-16777215/*",
            "bytes */16777216"
        ]
    );
    assert_eq!(recorded(&log).last().unwrap().body.len(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn a_large_stream_over_a_file_under_matches_patches_the_session() {
    let (location, _log) = session_server(vec![
        more(Some("bytes=0-8388607")),
        ok(&file("id-7", "a.bin", 1, "rev-2")),
    ]);
    let fixture = start_with(
        refresh_credential(),
        vec![
            token_answer(),
            listing(&[file("id-7", "a.bin", 3, "rev-1")]),
            opened(&location),
            listing(&[file("id-7", "a.bin", 3, "rev-1")]),
        ],
    );
    let mut writer = writer_at(
        &fixture,
        "/a.bin",
        Condition::Matches(RevisionToken::new("rev-1".to_owned())),
    )
    .await;
    writer.write_all(&pattern(PIECE + 1)).await.unwrap();
    writer.close().await.unwrap();
    let seen = fixture.requests();
    let open = nth(&seen, 2);
    assert_eq!(open.target(), "PATCH /upload/drive/v3/files/id-7");
    assert_eq!(open.param("uploadType"), Some("resumable"));
    assert_eq!(open.body, b"");
    assert_eq!(listings(&fixture), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn a_piece_stored_in_part_is_followed_by_the_bytes_after_it() {
    let data = pattern(PIECE + 1);
    let (location, log) = session_server(vec![
        more(Some("bytes=0-4194303")),
        ok(&file("id-2", "a.bin", 1, "rev-1")),
    ]);
    let fixture = start_with(refresh_credential(), api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    writer.write_all(&data).await.unwrap();
    writer.close().await.unwrap();
    assert_eq!(
        ranges(&log),
        ["bytes 0-8388607/*", "bytes 4194304-8388608/8388609"]
    );
    assert_eq!(assembled(&log), data);
}

#[tokio::test(flavor = "current_thread")]
async fn a_piece_answered_with_no_range_stored_nothing_and_is_an_error() {
    let (location, _log) = session_server(vec![more(None)]);
    let fixture = start_with(refresh_credential(), api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    let error = writer.write_all(&pattern(PIECE + 1)).await.unwrap_err();
    assert_eq!(kind_of(&error), ErrorKind::Other);
}

#[tokio::test(flavor = "current_thread")]
async fn under_none_a_large_stream_sends_no_listing_after_the_open() {
    let (location, log) = session_server(vec![
        more(Some("bytes=0-8388607")),
        ok(&file("id-2", "a.bin", 1, "rev-1")),
    ]);
    let fixture = start_with(refresh_credential(), api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    writer.write_all(&pattern(PIECE + 1)).await.unwrap();
    writer.close().await.unwrap();
    assert_eq!(listings(&fixture), 1);
    assert_eq!(recorded(&log).len(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn under_absent_a_name_taken_at_the_open_fails_with_no_session() {
    let fixture = start(vec![listing(&[file("id-2", "a.bin", 1, "rev-1")])]);
    let mut writer = writer_at(&fixture, "/a.bin", Condition::Absent).await;
    let error = writer.write_all(&pattern(PIECE + 1)).await.unwrap_err();
    assert_eq!(kind_of(&error), ErrorKind::AlreadyExists);
    assert!(
        !fixture
            .targets()
            .contains(&"POST /upload/drive/v3/files".to_owned())
    );
}

#[tokio::test(flavor = "current_thread")]
async fn under_absent_a_name_taken_before_the_last_request_fails_close() {
    let (location, log) = session_server(vec![more(Some("bytes=0-8388607"))]);
    let fixture = start_with(
        refresh_credential(),
        api_for_new(
            &location,
            vec![listing(&[file("id-2", "a.bin", 1, "rev-1")])],
        ),
    );
    let mut writer = writer_at(&fixture, "/a.bin", Condition::Absent).await;
    writer.write_all(&pattern(PIECE + 1)).await.unwrap();
    let error = writer.close().await.unwrap_err();
    assert_eq!(kind_of(&error), ErrorKind::AlreadyExists);
    assert_eq!(recorded(&log).len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn under_matches_a_stale_token_fails_at_the_open() {
    let stale = Condition::Matches(RevisionToken::new("rev-1".to_owned()));
    let fixture = start(vec![listing(&[file("id-2", "a.bin", 1, "rev-2")])]);
    let mut writer = writer_at(&fixture, "/a.bin", stale.clone()).await;
    let error = writer.write_all(&pattern(PIECE + 1)).await.unwrap_err();
    assert_eq!(kind_of(&error), ErrorKind::PreconditionFailed);
    assert!(
        !fixture
            .targets()
            .contains(&"PATCH /upload/drive/v3/files/id-2".to_owned())
    );
}

#[tokio::test(flavor = "current_thread")]
async fn under_matches_a_token_stale_before_the_last_request_fails_close() {
    let stale = Condition::Matches(RevisionToken::new("rev-1".to_owned()));
    let (location, log) = session_server(vec![more(Some("bytes=0-8388607"))]);
    let fixture = start_with(
        refresh_credential(),
        vec![
            token_answer(),
            listing(&[file("id-2", "a.bin", 1, "rev-1")]),
            opened(&location),
            listing(&[file("id-2", "a.bin", 1, "rev-3")]),
        ],
    );
    let mut writer = writer_at(&fixture, "/a.bin", stale).await;
    writer.write_all(&pattern(PIECE + 1)).await.unwrap();
    let error = writer.close().await.unwrap_err();
    assert_eq!(kind_of(&error), ErrorKind::PreconditionFailed);
    assert_eq!(recorded(&log).len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn a_small_stream_to_a_wrong_path_fails_close_with_its_kind() {
    let cases: Vec<(&str, Vec<Vec<u8>>, ErrorKind)> = vec![
        ("/nope/a.bin", vec![listing(&[])], ErrorKind::NotFound),
        (
            "/d",
            vec![listing(&[folder("id-1", "d")])],
            ErrorKind::IsADirectory,
        ),
        (
            "/f/x",
            vec![listing(&[file("id-1", "f", 1, "rev-1")])],
            ErrorKind::NotADirectory,
        ),
    ];
    for (path, answers, kind) in cases {
        let fixture = start(answers);
        let mut writer = writer_at(&fixture, path, Condition::None).await;
        writer.write_all(b"abc").await.unwrap();
        let error = writer.close().await.unwrap_err();
        assert_eq!(kind_of(&error), kind, "{path}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn a_piece_answered_503_fails_the_stream_and_nothing_more_is_sent() {
    let (location, log) = session_server(vec![failure("503 Service Unavailable", "{}")]);
    let fixture = start_with(refresh_credential(), api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    let error = writer.write_all(&pattern(PIECE + 1)).await.unwrap_err();
    assert_eq!(kind_of(&error), ErrorKind::Unavailable);
    let api_sent = fixture.targets().len();
    assert!(writer.write_all(b"x").await.is_err());
    assert!(writer.close().await.is_err());
    assert_eq!(fixture.targets().len(), api_sent);
    assert_eq!(recorded(&log).len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn a_piece_answered_503_then_308_is_sent_twice_and_the_stream_goes_on() {
    let (location, log) = session_server(vec![
        failure("503 Service Unavailable", "{}"),
        more(Some("bytes=0-8388607")),
        ok(&file("id-2", "a.bin", 1, "rev-1")),
    ]);
    let fixture = start_with_attempts(refresh_credential(), 2, api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    writer.write_all(&pattern(PIECE + 1)).await.unwrap();
    writer.close().await.unwrap();
    assert_eq!(
        ranges(&log),
        [
            "bytes 0-8388607/*",
            "bytes 0-8388607/*",
            "bytes 8388608-8388608/8388609"
        ]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn the_largest_body_a_stream_sends_is_one_piece() {
    let (location, log) = session_server(vec![
        more(Some("bytes=0-8388607")),
        more(Some("bytes=0-16777215")),
        ok(&file("id-2", "a.bin", 1, "rev-1")),
    ]);
    let fixture = start_with(refresh_credential(), api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    for chunk in pattern(20 * 1024 * 1024).chunks(3 * 1024 * 1024) {
        writer.write_all(chunk).await.unwrap();
    }
    writer.close().await.unwrap();
    let largest = recorded(&log)
        .iter()
        .map(|seen| seen.body.len())
        .max()
        .unwrap();
    assert_eq!(largest, PIECE);
}

#[tokio::test(flavor = "current_thread")]
async fn a_writer_dropped_after_nine_mebibytes_logs_one_error_and_stores_nothing() {
    let (location, log) = session_server(vec![more(Some("bytes=0-8388607"))]);
    let fixture = start_with(refresh_credential(), api_for_new(&location, vec![]));
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    writer.write_all(&pattern(9 * 1024 * 1024)).await.unwrap();
    let logged = Arc::new(AtomicUsize::new(0));
    with_default(CountsErrors(Arc::clone(&logged)), || drop(writer));
    assert_eq!(logged.load(Ordering::SeqCst), 1);
    assert_eq!(recorded(&log).len(), 1);
    assert!(
        fixture
            .requests()
            .iter()
            .all(|seen| seen.method != "PUT" && seen.method != "PATCH")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_writer_dropped_after_three_bytes_logs_one_error_and_sends_nothing() {
    let fixture = start(vec![]);
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    writer.write_all(b"abc").await.unwrap();
    let logged = Arc::new(AtomicUsize::new(0));
    with_default(CountsErrors(Arc::clone(&logged)), || drop(writer));
    assert_eq!(logged.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.targets().len(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn a_closed_writer_logs_no_error() {
    let fixture = start(vec![listing(&[]), ok(&file("id-2", "a.bin", 3, "rev-1"))]);
    let mut writer = writer_at(&fixture, "/a.bin", Condition::None).await;
    writer.write_all(b"abc").await.unwrap();
    writer.close().await.unwrap();
    let logged = Arc::new(AtomicUsize::new(0));
    with_default(CountsErrors(Arc::clone(&logged)), || drop(writer));
    assert_eq!(logged.load(Ordering::SeqCst), 0);
}
