//! One folder of Google Drive as a `Bucket`, over Drive's HTTP API through `reqwest`.
//!
//! Available with the `gdrive` feature, which builds with Rust 1.89.
//!
//! # What it is
//!
//! [`GoogleDriveBucket`] treats one Drive folder, given by its id (the last part of the folder's
//! address in a browser), as the bucket: `/` is that folder, and every other path is below it.
//! The folder must exist; there is no `ensure`. `BlockingBucket` wraps it for synchronous code.
//!
//! # Credentials
//!
//! [`GoogleDriveCredential`] is one of two things:
//!
//! - `RefreshToken`: a person's refresh token and the OAuth client it was given to. The sign-in
//!   in a browser that produces a refresh token is the program's own step.
//! - `ServiceAccountKey`: the text of a service account's JSON key file. A service account has
//!   no storage quota and cannot own files, so its folder must be in a shared drive, shared with
//!   the account's email address; there it needs the Manager role to remove a file for good.
//!
//! The bucket gets its access tokens from Google by itself and asks for the permission
//! `https://www.googleapis.com/auth/drive`. `Debug` prints the secrets as `<redacted>`.
//!
//! # Example
//!
//! ```no_run
//! use os_shim::bucket::google_drive::{GoogleDriveBucket, GoogleDriveConfig, GoogleDriveCredential};
//! use os_shim::bucket::{Bucket as _, Condition};
//! use std::path::Path;
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let credential = GoogleDriveCredential::ServiceAccountKey(std::fs::read_to_string("key.json")?);
//! let config = GoogleDriveConfig::new(std::env::var("DRIVE_FOLDER_ID")?, credential);
//! let bucket = GoogleDriveBucket::new(config);
//! bucket.create_folder(Path::new("/reports")).await?;
//! let token = bucket.put(Path::new("/reports/q3.pdf"), b"%PDF-1.7", &Condition::Absent).await?;
//! assert_eq!(bucket.get(Path::new("/reports/q3.pdf")).await?.1, token);
//! # Ok(())
//! # }
//! ```
//!
//! # What a call sends and costs
//!
//! Drive finds a child by name only through a listing, so a call first sends one listing per
//! name of its path and keeps no ids between calls. Google prices a listing at 100 quota units,
//! a read of one item at 5, a create, update, delete or copy at 50 and a download at 200; one
//! credential has 325,000 units a minute and a project 1,000,000. With `n` the number of names
//! in the path (2 for `/reports/q3.pdf`):
//!
//! | Call | Requests | Quota units |
//! | --- | --- | --- |
//! | `head` | `n` listings; none for `/` | `100n` |
//! | `get`, `get_range`, `read_stream` | `n` listings, then one download | `100n + 200` |
//! | `put`, up to 5,000,000 bytes | `n` listings, then one upload | `100n + 50` |
//! | `put` above that; `write_stream` above 8 MiB | `n` listings, one request that opens an upload session, then the bytes: one request for `put`, one per 8 MiB for a stream | Google publishes no price for the session requests |
//! | `delete` | `n` listings, then one delete; no delete when nothing is there | `100n + 50` |
//! | `list`, direct children | `n` listings for the folder, then one per 1,000 entries | `100n + 100` a page |
//! | `list`, everything below | as above, plus one listing per folder below | 100 a folder |
//! | `create_folder` | one listing per level down to the first missing one, then one create per missing level | 100 a listing, 50 a create |
//! | `remove_folder` | `n` listings, one delete | `100n + 50` |
//! | `rename`, `copy` | the listings of both paths, one request, and one delete when something was at the destination | `100(n + m) + 50`, or `+ 100` |
//! | `reachable` | one read of the root folder | 5 |
//!
//! A stream holds one piece: a read is one download, and a write above 8 MiB is sent in pieces of
//! 8 MiB. `rename` is one request, for a file or for a folder with everything in it; the item
//! keeps its revision token and gets a new modification time.
//!
//! # Things that bite
//!
//! - A call walks its path: one listing per name, at 100 quota units each, and no id kept.
//! - A condition is two steps. Drive has no conditional request, so a put or a delete under a
//!   condition reads the file's revision id and then writes. Two callers at once can both pass,
//!   and `guarantees()` holds none of `ConditionalWriteInOneStep`, `CreateOnlyWriteInOneStep`
//!   and `ConditionalDeleteInOneStep`.
//! - Two files can share a name. When a folder holds several entries of one name, the oldest is
//!   the entry and the others are not seen. Two puts under `Condition::Absent` at once can leave
//!   such a pair.
//! - Documents made in Google's own editors (Docs, Sheets, Slides, Forms and the like),
//!   shortcuts, items in the trash and items whose name holds a `/` are not listed and no path
//!   reaches them. Every uploaded file, of any type, is a file.
//! - A removal is for good: nothing goes to the Drive trash. `remove_folder` removes everything
//!   below the folder, the items the bucket does not show included.
//! - The bucket needs a tokio runtime with its IO and time drivers on; `BlockingBucket` builds
//!   one.
//! - An upload session left by a writer that was dropped is dropped by Google after one week.
//! - `with_max_attempts` repeats a request Google asks to be sent again. A create repeated after
//!   Drive applied it, with its answer lost, leaves a second file of the same name and bytes,
//!   which the older one hides.
//! - An answer body the bucket cannot decode fails with `ErrorKind::Other`, and a piece of an
//!   upload that Drive reports it stored none of fails the stream with `ErrorKind::Other`.

mod streams;

use super::paths::lexical;
use super::{Bucket, Condition, Depth, Guarantee, Guarantees, RevisionToken};
use crate::error::{ErrorKind, Result, StorageError};
use crate::{BoxFuture, FileMetadata, WalkEntry};
use alloc::sync::Arc;
use aws_lc_rs::rand::{SystemRandom, fill};
use aws_lc_rs::signature::{RSA_PKCS1_SHA256, RsaKeyPair};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use core::fmt;
use core::future::ready;
use core::time::Duration;
use futures_io::{AsyncRead, AsyncWrite};
use reqwest::{Client, RequestBuilder, Response};
use rustls_pki_types::PrivatePkcs8KeyDer;
use rustls_pki_types::pem::PemObject as _;
use serde::Deserialize;
use serde_json::json;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::time::sleep;

/// The longest whole-second wait before a repeat.
const LONGEST_WAIT_SECONDS: u64 = 32;

/// The MIME type of a Drive folder.
const FOLDER: &str = "application/vnd.google-apps.folder";

/// The prefix of the MIME type of every item Google makes itself.
const GOOGLE_ITEMS: &str = "application/vnd.google-apps.";

/// The fields a listing asks for.
const LIST_FIELDS: &str =
    "nextPageToken,files(id,name,mimeType,size,createdTime,modifiedTime,headRevisionId)";

/// The most bytes one upload request carries.
const ONE_REQUEST_LIMIT: usize = 5_000_000;

/// The status a session answers a piece with when it holds the piece and wants more.
const RESUME_INCOMPLETE: u16 = 308;

/// The permission a token is asked for.
const SCOPE: &str = "https://www.googleapis.com/auth/drive";

/// The audience of a service account's signed statement.
const TOKEN_AUDIENCE: &str = "https://oauth2.googleapis.com/token";

/// The fields an upload answers with.
const UPLOAD_FIELDS: &str = "id,name,mimeType,size,createdTime,modifiedTime,headRevisionId";

/// What `GoogleDriveBucket` proves who it is with.
///
/// `Debug` prints the client secret, the refresh token and the key file's text as `<redacted>`.
#[derive(Clone)]
#[non_exhaustive]
pub enum GoogleDriveCredential {
    /// A person's consent: the refresh token Google gave, and the OAuth client it was given to.
    RefreshToken {
        client_id: String,
        client_secret: String,
        refresh_token: String,
    },
    /// The text of a service account's JSON key file.
    ServiceAccountKey(String),
}

impl fmt::Debug for GoogleDriveCredential {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.clone() {
            Self::RefreshToken {
                client_id,
                client_secret,
                refresh_token,
            } => f
                .debug_struct("RefreshToken")
                .field("client_id", &client_id)
                .field("client_secret", &redacted(&client_secret))
                .field("refresh_token", &redacted(&refresh_token))
                .finish(),
            Self::ServiceAccountKey(_) => f
                .debug_tuple("ServiceAccountKey")
                .field(&"<redacted>")
                .finish(),
        }
    }
}

/// The Drive folder to reach, and the credential every request is made with.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GoogleDriveConfig {
    pub credential: GoogleDriveCredential,
    /// How many times the bucket sends a request, at least once.
    pub max_attempts: u32,
    /// The id of the folder that is `/`: the last part of the folder's address in a browser.
    pub root_folder_id: String,
}

impl GoogleDriveConfig {
    /// A configuration from the root folder's id and the credential.
    #[inline]
    #[must_use]
    pub const fn new(root_folder_id: String, credential: GoogleDriveCredential) -> Self {
        Self {
            credential,
            max_attempts: 1,
            root_folder_id,
        }
    }

    /// The same configuration with each request sent up to `attempts` times. No answer, a rate
    /// limit answer (403 `rateLimitExceeded` or `userRateLimitExceeded`, 429) and 500, 502, 503
    /// and 504 repeat, after a wait that doubles from 1 second to 32 plus a random time below
    /// 1 second; `0` and `1` send each request once.
    ///
    /// A create repeated after Drive applied it, with its answer lost, leaves a second file of
    /// the same name and bytes, which the older one hides.
    #[inline]
    #[must_use]
    pub const fn with_max_attempts(mut self, attempts: u32) -> Self {
        self.max_attempts = attempts;
        self
    }
}

/// A wait of the given length; the bucket awaits it before it sends a request again.
type Wait = Arc<dyn Fn(Duration) -> BoxFuture<'static, ()> + Send + Sync>;

/// One folder of Google Drive as a bucket.
///
/// Every call walks its path again from the root folder and keeps no id. Items Google makes
/// itself, names with a `/`, `.` and `..`, and trashed items do not exist for it. A file's token
/// is its head revision id; Drive has no conditional request, so a condition is one listing and
/// then one write. A delete removes the file for good.
///
/// Available with the `gdrive` feature. It implements `Bucket`; wrap it in [`BlockingBucket`] for
/// synchronous code.
///
/// [`BlockingBucket`]: super::BlockingBucket
pub struct GoogleDriveBucket {
    /// Where the API is: `https://www.googleapis.com`, or a test's server.
    api: String,
    /// The HTTP client every request goes through.
    client: Client,
    /// The folder and the credential.
    config: GoogleDriveConfig,
    /// The access token in use, once one was fetched.
    token: Mutex<Option<String>>,
    /// Where tokens come from: `https://oauth2.googleapis.com/token`, or a test's server.
    token_endpoint: String,
    /// The wait before a repeat: `tokio::time::sleep` outside tests.
    wait: Wait,
}

/// What a service account's key file holds that the login needs.
#[derive(Deserialize)]
struct ServiceAccountKey {
    /// The account's address.
    client_email: String,
    /// The PEM of the PKCS#8 private key.
    private_key: String,
    /// The id of the private key.
    private_key_id: String,
}

/// The token endpoint's successful answer.
#[derive(Deserialize)]
struct TokenAnswer {
    /// The token.
    access_token: String,
}

/// One page of a listing.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FileList {
    /// The entries of the page.
    #[serde(default)]
    files: Vec<DriveFile>,
    /// Where the next page starts, when there is one.
    next_page_token: Option<String>,
}

/// One item of Drive, as the API describes it.
#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
struct DriveFile {
    /// When the item was created, in Google's fixed text form.
    #[serde(default)]
    created_time: String,
    /// The current revision of a file's bytes.
    head_revision_id: Option<String>,
    /// The item's id.
    id: String,
    /// The item's MIME type.
    #[serde(default)]
    mime_type: String,
    /// When the item last changed.
    #[serde(default)]
    modified_time: String,
    /// The item's name.
    name: String,
    /// The length in bytes, as decimal text.
    size: Option<String>,
}

impl DriveFile {
    /// Whether the item is a folder.
    fn is_folder(&self) -> bool {
        self.mime_type == FOLDER
    }

    /// The folder with `id`, whose other fields are not known.
    fn root(id: String) -> Self {
        Self {
            created_time: String::new(),
            head_revision_id: None,
            id,
            mime_type: FOLDER.to_owned(),
            modified_time: String::new(),
            name: String::new(),
            size: None,
        }
    }
}

/// What a write at a path needs, once its checks passed.
struct Target {
    /// The file now at the path, if any.
    existing: Option<DriveFile>,
    /// The folder the file goes in.
    folder: DriveFile,
    /// The file's name.
    name: String,
}

/// The answer to the creation of an item.
#[derive(Deserialize)]
struct Created {
    /// The new item's id.
    id: String,
}

/// The type of an item, as a read of the type alone answers.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Kind {
    /// The item's MIME type.
    #[serde(default)]
    mime_type: String,
}

/// What a walk of a path reaches.
enum Found {
    /// The item at the path.
    Entry(DriveFile),
    /// A file is above the path.
    FileAbove,
    /// Nothing is at the path.
    Missing,
}

/// Google's JSON for a failed request.
#[derive(Deserialize)]
struct Failure {
    /// The failure.
    error: FailureBody,
}

/// The body of Google's failure.
#[derive(Deserialize)]
struct FailureBody {
    /// The reasons, the first being the main one.
    #[serde(default)]
    errors: Vec<Reason>,
    /// What Google says went wrong.
    message: String,
}

/// One reason of a failure.
#[derive(Deserialize)]
struct Reason {
    /// Google's code for the reason.
    reason: String,
}

impl fmt::Debug for GoogleDriveBucket {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GoogleDriveBucket")
            .field("root_folder_id", &self.config.root_folder_id)
            .finish_non_exhaustive()
    }
}

impl GoogleDriveBucket {
    /// The signed statement a service account trades for an access token.
    fn assertion(key: &str) -> Result<String> {
        let parsed: ServiceAccountKey = serde_json::from_str(key)
            .map_err(|error| StorageError::new(ErrorKind::InvalidInput, error))?;
        let der = PrivatePkcs8KeyDer::from_pem_slice(parsed.private_key.as_bytes())
            .map_err(|error| StorageError::new(ErrorKind::InvalidInput, error.to_string()))?;
        let pair = RsaKeyPair::from_pkcs8(der.secret_pkcs8_der())
            .map_err(|error| StorageError::new(ErrorKind::InvalidInput, error.to_string()))?;
        let issued = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| StorageError::new(ErrorKind::Other, error))?
            .as_secs();
        let expires = issued.saturating_add(3600);
        let header = json!({"alg": "RS256", "typ": "JWT", "kid": parsed.private_key_id});
        let claims = json!({
            "iss": parsed.client_email,
            "scope": SCOPE,
            "aud": TOKEN_AUDIENCE,
            "iat": issued,
            "exp": expires,
        });
        let signed = format!(
            "{}.{}",
            URL_SAFE_NO_PAD.encode(header.to_string()),
            URL_SAFE_NO_PAD.encode(claims.to_string())
        );
        let mut signature = vec![0; pair.public_modulus_len()];
        pair.sign(
            &RSA_PKCS1_SHA256,
            &SystemRandom::new(),
            signed.as_bytes(),
            &mut signature,
        )
        .map_err(|error| StorageError::new(ErrorKind::Other, error.to_string()))?;
        Ok(format!("{signed}.{}", URL_SAFE_NO_PAD.encode(signature)))
    }

    /// A bucket that sends its requests to other addresses, for tests.
    fn at(config: GoogleDriveConfig, api: String, token_endpoint: String, wait: Wait) -> Self {
        Self {
            api,
            client: Client::new(),
            config,
            token: Mutex::new(None),
            token_endpoint,
            wait,
        }
    }

    /// The entries of the folder `parent`, or only those named `name`; of several with one name
    /// the oldest stays.
    async fn children(&self, parent: &str, name: Option<&str>) -> Result<Vec<DriveFile>> {
        let mut files = self.listed(parent, name).await?;
        files.retain(|file| file.is_folder() || !file.mime_type.starts_with(GOOGLE_ITEMS));
        files.retain(|file| !file.name.contains('/') && file.name != "." && file.name != "..");
        files.sort_by(|left, right| {
            (&left.name, &left.created_time, &left.id).cmp(&(
                &right.name,
                &right.created_time,
                &right.id,
            ))
        });
        files.dedup_by(|later, first| later.name == first.name);
        Ok(files)
    }

    /// Copy the file at `from` to `to`, and answer its size.
    async fn copy_now(&self, from: &Path, to: &Path) -> Result<u64> {
        let (_, from_names) = split(from)?;
        let (_, to_names) = split(to)?;
        let source = match self.resolve(&from_names).await? {
            Found::FileAbove => return Err(StorageError::from_kind(ErrorKind::NotADirectory)),
            Found::Entry(found) if found.is_folder() => {
                return Err(StorageError::from_kind(ErrorKind::InvalidInput));
            }
            Found::Entry(found) => found,
            Found::Missing => return Err(StorageError::from_kind(ErrorKind::NotFound)),
        };
        let Some((name, parent_names)) = to_names.split_last() else {
            return Err(StorageError::from_kind(ErrorKind::IsADirectory));
        };
        let parent = self.parent_folder(parent_names).await?;
        let existing = self.entry_named(&parent.id, name).await?;
        if existing.as_ref().is_some_and(DriveFile::is_folder) {
            return Err(StorageError::from_kind(ErrorKind::IsADirectory));
        }
        if existing.as_ref().is_some_and(|found| found.id == source.id) {
            return Ok(size_of(&source));
        }
        let url = format!("{}/drive/v3/files/{}/copy", self.api, source.id);
        let described = json!({"name": name, "parents": [parent.id]}).to_string();
        self.send(|client| {
            client
                .post(&url)
                .query(&[("supportsAllDrives", "true"), ("fields", "id")])
                .header("Content-Type", "application/json")
                .body(described.clone())
        })
        .await?;
        if let Some(replaced) = existing {
            self.delete_id(&replaced.id).await?;
        }
        Ok(size_of(&source))
    }

    /// Make the folder at `path` and every folder above it that is missing.
    async fn create_folder_now(&self, path: &Path) -> Result<()> {
        let (_, names) = split(path)?;
        let mut current = self.config.root_folder_id.clone();
        let mut fresh = false;
        for (index, name) in names.iter().enumerate() {
            if !fresh {
                match self.entry_named(&current, name).await? {
                    Some(found) if found.is_folder() => {
                        current = found.id;
                        continue;
                    }
                    Some(_) if index.saturating_add(1) == names.len() => {
                        return Err(StorageError::from_kind(ErrorKind::AlreadyExists));
                    }
                    Some(_) => return Err(StorageError::from_kind(ErrorKind::NotADirectory)),
                    None => {}
                }
            }
            current = self.make_folder(&current, name).await?;
            fresh = true;
        }
        Ok(())
    }

    /// The token to send, fetching one when none is held.
    async fn current_token(&self) -> Result<String> {
        let held = self
            .token
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        match held {
            Some(token) => Ok(token),
            None => self.fresh_token().await,
        }
    }

    /// Remove the item `id` for good.
    async fn delete_id(&self, id: &str) -> Result<()> {
        let url = format!("{}/drive/v3/files/{id}", self.api);
        self.send(|client| client.delete(&url).query(&[("supportsAllDrives", "true")]))
            .await?;
        Ok(())
    }

    /// Remove the file at `path` when `condition` holds.
    async fn delete_now(&self, path: &Path, condition: &Condition) -> Result<()> {
        let (_, names) = split(path)?;
        let found = match self.resolve(&names).await? {
            Found::Entry(found) => Some(found),
            Found::FileAbove => return Err(StorageError::from_kind(ErrorKind::NotADirectory)),
            Found::Missing => None,
        };
        if found.as_ref().is_some_and(DriveFile::is_folder) {
            return Err(StorageError::from_kind(ErrorKind::IsADirectory));
        }
        check(condition, found.as_ref())?;
        let Some(file) = found else { return Ok(()) };
        self.delete_id(&file.id).await
    }

    /// The entry of the folder `parent` that the bucket shows under `name`.
    async fn entry_named(&self, parent: &str, name: &str) -> Result<Option<DriveFile>> {
        Ok(self.children(parent, Some(name)).await?.into_iter().next())
    }

    /// The item at `names`, or the error a path with nothing there answers.
    async fn existing(&self, names: &[String]) -> Result<DriveFile> {
        match self.resolve(names).await? {
            Found::Entry(found) => Ok(found),
            Found::FileAbove => Err(StorageError::from_kind(ErrorKind::NotADirectory)),
            Found::Missing => Err(StorageError::from_kind(ErrorKind::NotFound)),
        }
    }

    /// Turn an answer that is not a success into its error.
    async fn finish(answer: Response) -> Result<Response> {
        if answer.status().is_success() {
            return Ok(answer);
        }
        let status = answer.status().as_u16();
        let body = answer.bytes().await.map_err(request_failed)?;
        Err(classify(status, &body))
    }

    /// A new access token from Google's token endpoint.
    async fn fresh_token(&self) -> Result<String> {
        let form: Vec<(&str, String)> = match self.config.credential.clone() {
            GoogleDriveCredential::RefreshToken {
                client_id,
                client_secret,
                refresh_token,
            } => vec![
                ("grant_type", "refresh_token".to_owned()),
                ("client_id", client_id),
                ("client_secret", client_secret),
                ("refresh_token", refresh_token),
            ],
            GoogleDriveCredential::ServiceAccountKey(key) => vec![
                (
                    "grant_type",
                    "urn:ietf:params:oauth:grant-type:jwt-bearer".to_owned(),
                ),
                ("assertion", Self::assertion(&key)?),
            ],
        };
        let answer = self
            .client
            .post(&self.token_endpoint)
            .form(&form)
            .send()
            .await
            .map_err(request_failed)?;
        let status = answer.status().as_u16();
        let body = answer.bytes().await.map_err(request_failed)?;
        if status != 200 {
            let kind = if matches!(status, 429 | 500 | 502 | 503 | 504) {
                ErrorKind::Unavailable
            } else {
                ErrorKind::PermissionDenied
            };
            return Err(StorageError::new(
                kind,
                format!(
                    "the token endpoint answered {status}: {}",
                    String::from_utf8_lossy(&body)
                ),
            ));
        }
        let token = serde_json::from_slice::<TokenAnswer>(&body)
            .map_err(|error| StorageError::new(ErrorKind::Other, error))?
            .access_token;
        *self.token.lock().unwrap_or_else(PoisonError::into_inner) = Some(token.clone());
        Ok(token)
    }

    /// The bytes at `path` and the token of that version.
    async fn get_now(&self, path: &Path) -> Result<(Vec<u8>, RevisionToken)> {
        let (_, names) = split(path)?;
        let found = self.existing(&names).await?;
        if found.is_folder() {
            return Err(StorageError::from_kind(ErrorKind::IsADirectory));
        }
        let token = token_of(&found)?;
        let url = format!("{}/drive/v3/files/{}", self.api, found.id);
        let answer = self
            .send(|client| {
                client
                    .get(&url)
                    .query(&[("alt", "media"), ("supportsAllDrives", "true")])
            })
            .await?;
        let bytes = answer.bytes().await.map_err(request_failed)?;
        Ok((bytes.to_vec(), token))
    }

    /// Up to `length` bytes of the file at `path`, from `offset`.
    async fn get_range_now(&self, path: &Path, offset: u64, length: u64) -> Result<Vec<u8>> {
        let (_, names) = split(path)?;
        let found = self.existing(&names).await?;
        if found.is_folder() {
            return Err(StorageError::from_kind(ErrorKind::IsADirectory));
        }
        let size = size_of(&found);
        if length == 0 || offset >= size {
            return Ok(Vec::new());
        }
        let last = offset
            .saturating_add(length.saturating_sub(1))
            .min(size.saturating_sub(1));
        let url = format!("{}/drive/v3/files/{}", self.api, found.id);
        let answer = self
            .repeated(|| async {
                let sent = self
                    .send_raw(|client| {
                        client
                            .get(&url)
                            .query(&[("alt", "media"), ("supportsAllDrives", "true")])
                            .header("Range", format!("bytes={offset}-{last}"))
                    })
                    .await?;
                if sent.status().as_u16() == 416 {
                    Ok(sent)
                } else {
                    Self::finish(sent).await
                }
            })
            .await?;
        if answer.status().as_u16() == 416 {
            return Ok(Vec::new());
        }
        let bytes = answer.bytes().await.map_err(request_failed)?;
        Ok(bytes.to_vec())
    }

    /// Kind, size, modification time and token of what is at `path`.
    async fn head_now(&self, path: &Path) -> Result<FileMetadata> {
        let (_, names) = split(path)?;
        if names.is_empty() {
            return Ok(FileMetadata::new(true, false, 0, None, None));
        }
        let found = self.existing(&names).await?;
        let modified = parse_time(&found.modified_time);
        if found.is_folder() {
            return Ok(FileMetadata::new(true, false, 0, modified, None));
        }
        Ok(FileMetadata::new(
            false,
            true,
            size_of(&found),
            modified,
            found.head_revision_id.map(RevisionToken::new),
        ))
    }

    /// The entries below `folder`, to `depth`.
    async fn list_now(&self, folder: &Path, depth: Depth) -> Result<Vec<WalkEntry>> {
        let (resolved, names) = split(folder)?;
        let start = match self.resolve(&names).await? {
            Found::Entry(found) if found.is_folder() => found,
            Found::Entry(_) | Found::FileAbove => {
                return Err(StorageError::from_kind(ErrorKind::NotADirectory));
            }
            Found::Missing => return Ok(Vec::new()),
        };
        let mut entries = Vec::new();
        let mut pending = vec![(start.id, resolved)];
        while let Some((id, location)) = pending.pop() {
            for child in self.children(&id, None).await? {
                let path = location.join(&child.name);
                let is_folder = child.is_folder();
                if is_folder && depth == Depth::All {
                    pending.push((child.id, path.clone()));
                }
                entries.push(WalkEntry::new(path, is_folder, !is_folder));
            }
        }
        entries.sort_by(|left, right| left.path.cmp(&right.path));
        Ok(entries)
    }

    /// Every entry of the folder `parent`, or only those named `name`, with nothing dropped.
    async fn listed(&self, parent: &str, name: Option<&str>) -> Result<Vec<DriveFile>> {
        let mut query = format!("'{parent}' in parents and trashed = false");
        if let Some(wanted) = name {
            query = format!(
                "{query} and name = '{}'",
                wanted.replace('\\', "\\\\").replace('\'', "\\'")
            );
        }
        let url = format!("{}/drive/v3/files", self.api);
        let mut files = Vec::new();
        let mut page: Option<String> = None;
        loop {
            let answer = self
                .send(|client| {
                    let request = client.get(&url).query(&[
                        ("q", query.as_str()),
                        ("fields", LIST_FIELDS),
                        ("pageSize", "1000"),
                        ("supportsAllDrives", "true"),
                        ("includeItemsFromAllDrives", "true"),
                    ]);
                    match page.as_deref() {
                        Some(token) => request.query(&[("pageToken", token)]),
                        None => request,
                    }
                })
                .await?;
            let listed = answer.json::<FileList>().await.map_err(request_failed)?;
            files.extend(listed.files);
            page = listed.next_page_token;
            if page.is_none() {
                break;
            }
        }
        if let Some(wanted) = name {
            files.retain(|file| file.name == wanted);
        }
        Ok(files)
    }

    /// Make a folder named `name` in the folder `parent`, and answer its id.
    async fn make_folder(&self, parent: &str, name: &str) -> Result<String> {
        let url = format!("{}/drive/v3/files", self.api);
        let described = json!({"name": name, "mimeType": FOLDER, "parents": [parent]}).to_string();
        let answer = self
            .send(|client| {
                client
                    .post(&url)
                    .query(&[("supportsAllDrives", "true"), ("fields", "id")])
                    .header("Content-Type", "application/json")
                    .body(described.clone())
            })
            .await?;
        Ok(answer.json::<Created>().await.map_err(request_failed)?.id)
    }

    /// A bucket over `config.root_folder_id`. It sends nothing: a credential that is malformed
    /// or refused fails the first call.
    #[inline]
    #[must_use]
    pub fn new(config: GoogleDriveConfig) -> Self {
        Self::at(
            config,
            "https://www.googleapis.com".to_owned(),
            TOKEN_AUDIENCE.to_owned(),
            Arc::new(|duration| Box::pin(sleep(duration))),
        )
    }

    /// Open an upload session for a new file, or for the file `existing`, and answer its address.
    async fn open_session(&self, existing: Option<&str>, described: &str) -> Result<String> {
        let query = [
            ("uploadType", "resumable"),
            ("supportsAllDrives", "true"),
            ("fields", UPLOAD_FIELDS),
        ];
        let opened = if let Some(id) = existing {
            let url = format!("{}/upload/drive/v3/files/{id}", self.api);
            self.send(|client| client.patch(&url).query(&query).body(Vec::new()))
                .await?
        } else {
            let url = format!("{}/upload/drive/v3/files", self.api);
            self.send(|client| {
                client
                    .post(&url)
                    .query(&query)
                    .header("Content-Type", "application/json; charset=UTF-8")
                    .body(described.to_owned())
            })
            .await?
        };
        opened
            .headers()
            .get("location")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
            .ok_or_else(|| {
                StorageError::new(ErrorKind::Other, "the answer carries no Location header")
            })
    }

    /// The folder at `names`, or the error a path that is no folder answers.
    async fn parent_folder(&self, names: &[String]) -> Result<DriveFile> {
        match self.resolve(names).await? {
            Found::Entry(folder) if folder.is_folder() => Ok(folder),
            Found::Entry(_) | Found::FileAbove => {
                Err(StorageError::from_kind(ErrorKind::NotADirectory))
            }
            Found::Missing => Err(StorageError::from_kind(ErrorKind::NotFound)),
        }
    }

    /// Write `bytes` at `path` when `condition` holds.
    async fn put_now(
        &self,
        path: &Path,
        bytes: &[u8],
        condition: &Condition,
    ) -> Result<RevisionToken> {
        let (_, names) = split(path)?;
        let target = self.put_target(&names, condition).await?;
        let described = json!({"name": target.name, "parents": [target.folder.id]}).to_string();
        let existing_id = target.existing.map(|found| found.id);
        let stored = if bytes.len() > ONE_REQUEST_LIMIT {
            self.upload_session(existing_id.as_deref(), &described, bytes)
                .await?
        } else if let Some(id) = existing_id {
            self.upload_over(&id, bytes).await?
        } else {
            self.upload_new(&described, bytes).await?
        };
        token_of(&stored)
    }

    /// The folder, the name and the file now there for a write at `names`, once the checks of a
    /// write have passed: a folder at the path is `IsADirectory`, a missing parent `NotFound`, a
    /// file above `NotADirectory`, and then `condition` must hold.
    async fn put_target(&self, names: &[String], condition: &Condition) -> Result<Target> {
        let Some((name, parent)) = names.split_last() else {
            return Err(StorageError::from_kind(ErrorKind::IsADirectory));
        };
        let folder = match self.resolve(parent).await? {
            Found::Entry(folder) if folder.is_folder() => folder,
            Found::Entry(_) | Found::FileAbove => {
                return Err(StorageError::from_kind(ErrorKind::NotADirectory));
            }
            Found::Missing => return Err(StorageError::from_kind(ErrorKind::NotFound)),
        };
        let existing = self.entry_named(&folder.id, name).await?;
        if existing.as_ref().is_some_and(DriveFile::is_folder) {
            return Err(StorageError::from_kind(ErrorKind::IsADirectory));
        }
        check(condition, existing.as_ref())?;
        Ok(Target {
            existing,
            folder,
            name: name.clone(),
        })
    }

    /// Whether the root folder can be read.
    async fn reachable_now(&self) -> Result<()> {
        let url = format!("{}/drive/v3/files/{}", self.api, self.config.root_folder_id);
        let answer = self
            .send(|client| {
                client
                    .get(&url)
                    .query(&[("fields", "mimeType"), ("supportsAllDrives", "true")])
            })
            .await?;
        let kind = answer.json::<Kind>().await.map_err(request_failed)?;
        if kind.mime_type == FOLDER {
            Ok(())
        } else {
            Err(StorageError::from_kind(ErrorKind::NotADirectory))
        }
    }

    /// Remove the folder at `path` with everything below it; for `/`, everything below it.
    async fn remove_folder_now(&self, path: &Path) -> Result<()> {
        let (_, names) = split(path)?;
        let folder = match self.resolve(&names).await? {
            Found::Entry(found) if found.is_folder() => found,
            Found::Entry(_) | Found::FileAbove => {
                return Err(StorageError::from_kind(ErrorKind::NotADirectory));
            }
            Found::Missing => return Err(StorageError::from_kind(ErrorKind::NotFound)),
        };
        if names.is_empty() {
            for entry in self.listed(&folder.id, None).await? {
                self.delete_id(&entry.id).await?;
            }
            return Ok(());
        }
        self.delete_id(&folder.id).await
    }

    /// Move the file or folder at `from` to `to`.
    async fn rename_now(&self, from: &Path, to: &Path) -> Result<()> {
        let (from_lexical, from_names) = split(from)?;
        let (to_lexical, to_names) = split(to)?;
        if from_names.is_empty() {
            return Err(StorageError::from_kind(ErrorKind::InvalidInput));
        }
        let (located, source_parent) = self.resolve_located(&from_names).await?;
        let source = match located {
            Found::Entry(entry) => entry,
            Found::FileAbove => return Err(StorageError::from_kind(ErrorKind::NotADirectory)),
            Found::Missing => return Err(StorageError::from_kind(ErrorKind::NotFound)),
        };
        if from_lexical == to_lexical {
            return Ok(());
        }
        let Some((name, parent_names)) = to_names.split_last() else {
            return Err(StorageError::from_kind(if source.is_folder() {
                ErrorKind::NotFound
            } else {
                ErrorKind::IsADirectory
            }));
        };
        let parent = self.parent_folder(parent_names).await?;
        let existing = self.entry_named(&parent.id, name).await?;
        match existing.as_ref() {
            Some(found) if !source.is_folder() && found.is_folder() => {
                return Err(StorageError::from_kind(ErrorKind::IsADirectory));
            }
            Some(found) if source.is_folder() && !found.is_folder() => {
                return Err(StorageError::from_kind(ErrorKind::NotADirectory));
            }
            _ => {}
        }
        if source.is_folder() {
            if to_lexical.starts_with(&from_lexical) {
                return Err(StorageError::from_kind(ErrorKind::InvalidInput));
            }
            if let Some(found) = existing.as_ref()
                && !self.listed(&found.id, None).await?.is_empty()
            {
                return Err(StorageError::from_kind(ErrorKind::AlreadyExists));
            }
        }
        let url = format!("{}/drive/v3/files/{}", self.api, source.id);
        let moved = parent.id != source_parent;
        let described = json!({"name": name}).to_string();
        self.send(|client| {
            let request = client
                .patch(&url)
                .query(&[("supportsAllDrives", "true"), ("fields", "id")])
                .header("Content-Type", "application/json")
                .body(described.clone());
            if moved {
                request.query(&[
                    ("addParents", parent.id.as_str()),
                    ("removeParents", source_parent.as_str()),
                ])
            } else {
                request
            }
        })
        .await?;
        if let Some(replaced) = existing {
            self.delete_id(&replaced.id).await?;
        }
        Ok(())
    }

    /// Run `attempt` until it succeeds, fails with something other than `Unavailable`, or has run
    /// `max_attempts` times, waiting before each repeat.
    async fn repeated<T, Fut>(&self, attempt: impl Fn() -> Fut + Send + Sync) -> Result<T>
    where
        Fut: Future<Output = Result<T>> + Send,
    {
        let attempts = self.config.max_attempts.max(1);
        let mut sent = 1_u32;
        loop {
            match attempt().await {
                Err(error) if error.kind() == ErrorKind::Unavailable && sent < attempts => {
                    (self.wait)(backoff(sent)).await;
                    sent = sent.saturating_add(1);
                }
                outcome => return outcome,
            }
        }
    }

    /// Walk `names` from the root folder, one listing per level.
    async fn resolve(&self, names: &[String]) -> Result<Found> {
        Ok(self.resolve_located(names).await?.0)
    }

    /// Walk `names` like `resolve`, and give with it the id of the folder the item was found in.
    async fn resolve_located(&self, names: &[String]) -> Result<(Found, String)> {
        let mut parent = self.config.root_folder_id.clone();
        let mut current = DriveFile::root(parent.clone());
        for name in names {
            if !current.is_folder() {
                return Ok((Found::FileAbove, parent));
            }
            let Some(next) = self.entry_named(&current.id, name).await? else {
                return Ok((Found::Missing, parent));
            };
            parent = current.id;
            current = next;
        }
        Ok((Found::Entry(current), parent))
    }

    /// Send the request `build` makes, with a token, and turn a failure into its error; a repeat
    /// sends it again.
    async fn send(
        &self,
        build: impl Fn(&Client) -> RequestBuilder + Send + Sync,
    ) -> Result<Response> {
        self.repeated(|| async { Self::finish(self.send_raw(&build).await?).await })
            .await
    }

    /// Send the request `build` makes, with a token; a 401 gets one new token and one more send.
    async fn send_raw(
        &self,
        build: impl Fn(&Client) -> RequestBuilder + Send + Sync,
    ) -> Result<Response> {
        let token = self.current_token().await?;
        let first = build(&self.client)
            .bearer_auth(&token)
            .send()
            .await
            .map_err(request_failed)?;
        if first.status().as_u16() != 401 {
            return Ok(first);
        }
        let fresh = self.fresh_token().await?;
        build(&self.client)
            .bearer_auth(&fresh)
            .send()
            .await
            .map_err(request_failed)
    }

    /// `PUT` `body` to the upload session at `address` with the `Content-Range` `range`, sending no
    /// token and repeating as `send` does; the answer is a success or a 308, any other is an error.
    async fn session_put(&self, address: &str, range: &str, body: &[u8]) -> Result<Response> {
        self.repeated(|| async {
            let sent = self
                .client
                .put(address)
                .header("Content-Type", "application/octet-stream")
                .header("Content-Range", range)
                .body(body.to_vec())
                .send()
                .await
                .map_err(request_failed)?;
            if sent.status().as_u16() == RESUME_INCOMPLETE {
                return Ok(sent);
            }
            Self::finish(sent).await
        })
        .await
    }

    /// Create a file, in one request.
    async fn upload_new(&self, described: &str, bytes: &[u8]) -> Result<DriveFile> {
        let boundary = boundary_for(bytes);
        let mut body = format!(
            "--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{described}\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n"
        )
        .into_bytes();
        body.extend_from_slice(bytes);
        body.extend_from_slice(format!("\r\n--{boundary}--").as_bytes());
        let url = format!("{}/upload/drive/v3/files", self.api);
        let answer = self
            .send(|client| {
                client
                    .post(&url)
                    .query(&[
                        ("uploadType", "multipart"),
                        ("supportsAllDrives", "true"),
                        ("fields", UPLOAD_FIELDS),
                    ])
                    .header(
                        "Content-Type",
                        format!("multipart/related; boundary={boundary}"),
                    )
                    .body(body.clone())
            })
            .await?;
        answer.json().await.map_err(request_failed)
    }

    /// Replace the bytes of the file `id`, in one request.
    async fn upload_over(&self, id: &str, bytes: &[u8]) -> Result<DriveFile> {
        let url = format!("{}/upload/drive/v3/files/{id}", self.api);
        let answer = self
            .send(|client| {
                client
                    .patch(&url)
                    .query(&[
                        ("uploadType", "media"),
                        ("supportsAllDrives", "true"),
                        ("fields", UPLOAD_FIELDS),
                    ])
                    .header("Content-Type", "application/octet-stream")
                    .body(bytes.to_vec())
            })
            .await?;
        answer.json().await.map_err(request_failed)
    }

    /// Open an upload session for a new file, or for the file `existing`, and send the bytes to it.
    async fn upload_session(
        &self,
        existing: Option<&str>,
        described: &str,
        bytes: &[u8],
    ) -> Result<DriveFile> {
        let location = self.open_session(existing, described).await?;
        let answer = self
            .repeated(|| async {
                let sent = self
                    .client
                    .put(&location)
                    .header("Content-Type", "application/octet-stream")
                    .body(bytes.to_vec())
                    .send()
                    .await
                    .map_err(request_failed)?;
                Self::finish(sent).await
            })
            .await?;
        answer.json().await.map_err(request_failed)
    }
}

impl Bucket for GoogleDriveBucket {
    #[inline]
    fn copy<'call>(
        &'call self,
        from: &'call Path,
        to: &'call Path,
    ) -> BoxFuture<'call, Result<u64>> {
        Box::pin(self.copy_now(from, to))
    }

    #[inline]
    fn create_folder<'call>(&'call self, path: &'call Path) -> BoxFuture<'call, Result<()>> {
        Box::pin(self.create_folder_now(path))
    }

    #[inline]
    fn delete<'call>(
        &'call self,
        path: &'call Path,
        condition: &'call Condition,
    ) -> BoxFuture<'call, Result<()>> {
        Box::pin(self.delete_now(path, condition))
    }

    #[inline]
    fn get<'call>(
        &'call self,
        path: &'call Path,
    ) -> BoxFuture<'call, Result<(Vec<u8>, RevisionToken)>> {
        Box::pin(self.get_now(path))
    }

    #[inline]
    fn get_range<'call>(
        &'call self,
        path: &'call Path,
        offset: u64,
        length: u64,
    ) -> BoxFuture<'call, Result<Vec<u8>>> {
        Box::pin(self.get_range_now(path, offset, length))
    }

    #[inline]
    fn guarantees(&self) -> Guarantees {
        Guarantees::none()
            .with(Guarantee::EmptyFoldersExist)
            .with(Guarantee::FileRenameIsAtomic)
            .with(Guarantee::FolderRenameIsAtomic)
    }

    #[inline]
    fn head<'call>(&'call self, path: &'call Path) -> BoxFuture<'call, Result<FileMetadata>> {
        Box::pin(self.head_now(path))
    }

    #[inline]
    fn list<'call>(
        &'call self,
        folder: &'call Path,
        depth: Depth,
    ) -> BoxFuture<'call, Result<Vec<WalkEntry>>> {
        Box::pin(self.list_now(folder, depth))
    }

    #[inline]
    fn put<'call>(
        &'call self,
        path: &'call Path,
        bytes: &'call [u8],
        condition: &'call Condition,
    ) -> BoxFuture<'call, Result<RevisionToken>> {
        Box::pin(self.put_now(path, bytes, condition))
    }

    #[inline]
    fn reachable(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(self.reachable_now())
    }

    #[inline]
    fn read_stream<'bucket, 'call>(
        &'bucket self,
        path: &'call Path,
    ) -> BoxFuture<'call, Result<Box<dyn AsyncRead + Send + Unpin + 'bucket>>>
    where
        'bucket: 'call,
    {
        Box::pin(streams::read_stream(self, path))
    }

    #[inline]
    fn remove_folder<'call>(&'call self, path: &'call Path) -> BoxFuture<'call, Result<()>> {
        Box::pin(self.remove_folder_now(path))
    }

    #[inline]
    fn rename<'call>(
        &'call self,
        from: &'call Path,
        to: &'call Path,
    ) -> BoxFuture<'call, Result<()>> {
        Box::pin(self.rename_now(from, to))
    }

    #[inline]
    fn write_stream<'bucket, 'call>(
        &'bucket self,
        path: &'call Path,
        condition: Condition,
    ) -> BoxFuture<'call, Result<Box<dyn AsyncWrite + Send + Unpin + 'bucket>>>
    where
        'bucket: 'call,
    {
        Box::pin(ready(streams::write_stream(self, path, condition)))
    }
}

/// The multipart boundary: one that `bytes` do not hold.
fn boundary_for(bytes: &[u8]) -> String {
    let mut boundary = "os-shim-part".to_owned();
    while holds(bytes, format!("--{boundary}").as_bytes()) {
        boundary.push_str("-x");
    }
    boundary
}

/// Whether `condition` lets a write or a delete go ahead over `found`, the file now at the path.
fn check(condition: &Condition, found: Option<&DriveFile>) -> Result<()> {
    match (condition.clone(), found) {
        (Condition::Absent, Some(_)) => Err(StorageError::from_kind(ErrorKind::AlreadyExists)),
        (Condition::Matches(wanted), file)
            if file.and_then(|current| current.head_revision_id.as_deref())
                != Some(wanted.as_str()) =>
        {
            Err(StorageError::from_kind(ErrorKind::PreconditionFailed))
        }
        (Condition::Absent | Condition::Matches(_) | Condition::None, _) => Ok(()),
    }
}

/// The error for an answer that is not a success: its status and Google's `reason` decide the kind.
fn classify(status: u16, body: &[u8]) -> StorageError {
    let parsed = serde_json::from_slice::<Failure>(body).ok();
    let reason = parsed
        .as_ref()
        .and_then(|failure| failure.error.errors.first())
        .map(|first| first.reason.as_str());
    let kind = match (status, reason) {
        (404, _) => return StorageError::from_kind(ErrorKind::NotFound),
        (403, Some("fileNotDownloadable")) => ErrorKind::Unsupported,
        (403, Some("rateLimitExceeded" | "userRateLimitExceeded"))
        | (429 | 500 | 502 | 503 | 504, _) => ErrorKind::Unavailable,
        (401 | 403, _) => ErrorKind::PermissionDenied,
        _ => ErrorKind::Other,
    };
    let message = parsed.as_ref().map_or_else(
        || status.to_string(),
        |failure| {
            format!(
                "{status} {}: {}",
                reason.unwrap_or("unknown"),
                failure.error.message
            )
        },
    );
    StorageError::new(kind, message)
}

/// The wait before repeat number `repeat`, the first being 1: a whole number of seconds that
/// doubles from 1 to 32, plus a random time below 1 second.
fn backoff(repeat: u32) -> Duration {
    let seconds = 1_u64
        .checked_shl(repeat.saturating_sub(1))
        .map_or(LONGEST_WAIT_SECONDS, |doubled| {
            doubled.min(LONGEST_WAIT_SECONDS)
        });
    let mut noise = [0_u8; 4];
    let millis = if fill(&mut noise).is_ok() {
        noise
            .iter()
            .fold(0_u64, |total, byte| {
                total.saturating_mul(256).saturating_add(u64::from(*byte))
            })
            .checked_rem(1000)
            .unwrap_or(0)
    } else {
        0
    };
    Duration::from_secs(seconds).saturating_add(Duration::from_millis(millis))
}

/// What `Debug` prints in place of `secret`.
const fn redacted<T>(_secret: &T) -> &'static str {
    "<redacted>"
}

/// Whether `haystack` holds `needle`.
fn holds(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// The `InvalidInput` error for a path with a component that is not UTF-8.
fn not_utf8(path: &Path) -> StorageError {
    StorageError::new(
        ErrorKind::InvalidInput,
        format!("{} is not UTF-8", path.display()),
    )
}

/// The time `text` writes, in Google's form `2026-12-10T15:38:56.640Z`, or `None`.
fn parse_time(text: &str) -> Option<SystemTime> {
    let (date, clock) = text.strip_suffix('Z')?.split_once('T')?;
    let mut date_parts = date.split('-');
    let year: i64 = date_parts.next()?.parse().ok()?;
    let month: i64 = date_parts.next()?.parse().ok()?;
    let day: i64 = date_parts.next()?.parse().ok()?;
    if date_parts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let (whole, fraction) = clock.split_once('.').unwrap_or((clock, ""));
    let mut clock_parts = whole.split(':');
    let hour: i64 = clock_parts.next()?.parse().ok()?;
    let minute: i64 = clock_parts.next()?.parse().ok()?;
    let second: i64 = clock_parts.next()?.parse().ok()?;
    if clock_parts.next().is_some()
        || !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }
    if !fraction.chars().all(|digit| digit.is_ascii_digit()) {
        return None;
    }
    let padded: String = fraction.chars().chain("000".chars()).take(3).collect();
    let millis: i64 = padded.parse().ok()?;
    let shifted_year = if month <= 2 {
        year.checked_sub(1)?
    } else {
        year
    };
    let shifted_month = if month > 2 {
        month.checked_sub(3)?
    } else {
        month.checked_add(9)?
    };
    let era = shifted_year.div_euclid(400);
    let year_of_era = shifted_year.rem_euclid(400);
    let day_of_year = shifted_month
        .checked_mul(153)?
        .checked_add(2)?
        .div_euclid(5)
        .checked_add(day.checked_sub(1)?)?;
    let day_of_era = year_of_era
        .checked_mul(365)?
        .checked_add(year_of_era.div_euclid(4))?
        .checked_sub(year_of_era.div_euclid(100))?
        .checked_add(day_of_year)?;
    let days = era
        .checked_mul(146_097)?
        .checked_add(day_of_era)?
        .checked_sub(719_468)?;
    let seconds = days
        .checked_mul(86_400)?
        .checked_add(hour.checked_mul(3600)?)?
        .checked_add(minute.checked_mul(60)?)?
        .checked_add(second)?;
    let total = seconds.checked_mul(1000)?.checked_add(millis)?;
    UNIX_EPOCH.checked_add(Duration::from_millis(u64::try_from(total).ok()?))
}

/// The length of the file, or 0 when Google gave none.
fn size_of(file: &DriveFile) -> u64 {
    file.size
        .as_deref()
        .and_then(|text| text.parse().ok())
        .unwrap_or(0)
}

/// The names of `path`, and its lexical form.
fn split(path: &Path) -> Result<(PathBuf, Vec<String>)> {
    let resolved = lexical(path)?;
    let mut names = Vec::new();
    for component in resolved.components() {
        match component {
            Component::Prefix(shown) => {
                names.push(
                    shown
                        .as_os_str()
                        .to_str()
                        .ok_or_else(|| not_utf8(path))?
                        .to_owned(),
                );
            }
            Component::Normal(name) => {
                names.push(name.to_str().ok_or_else(|| not_utf8(path))?.to_owned());
            }
            Component::RootDir | Component::CurDir | Component::ParentDir => {}
        }
    }
    Ok((resolved, names))
}

/// The revision token of `file`, or the error for a file that has none.
fn token_of(file: &DriveFile) -> Result<RevisionToken> {
    file.head_revision_id
        .clone()
        .map(RevisionToken::new)
        .ok_or_else(|| StorageError::new(ErrorKind::Other, "the answer carries no headRevisionId"))
}

/// The error for a request that failed: `Other` for an answer that is not what was expected,
/// `Unavailable` for a store that could not be reached. The address is dropped: an upload
/// session's address is itself the permission to write to it.
fn request_failed(error: reqwest::Error) -> StorageError {
    let kind = if error.is_decode() {
        ErrorKind::Other
    } else {
        ErrorKind::Unavailable
    };
    StorageError::new(kind, error.without_url())
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "Tests use unwrap for brevity; panics indicate test failure"
)]
mod tests;
