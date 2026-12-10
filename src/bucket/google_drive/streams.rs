//! Streams over Google Drive: a download read piece by piece, and an upload in pieces, holding at
//! most one piece in memory.

use super::{GoogleDriveBucket, check, split};
use crate::bucket::Condition;
use crate::error::{ErrorKind, Result, StorageError};
use core::future::Future;
use core::mem;
use core::pin::Pin;
use core::task::{Context, Poll, ready};
use futures_io::{AsyncRead, AsyncWrite};
use reqwest::Response;
use serde_json::json;
use std::io;
use std::path::{Path, PathBuf};
use tracing::error;

/// The size of each piece of an upload: 8 MiB, the S3 writer's part size, and a multiple of the
/// 256 KiB Drive requires of every piece but the last.
const PIECE_LEN: usize = 8 * 1024 * 1024;

/// A request in flight.
type Flight<'bucket, T> = Pin<Box<dyn Future<Output = T> + Send + 'bucket>>;

/// What a read of the download gave: the answer handed back, and the next piece or `None` at the end.
type Read = (Response, Result<Option<Vec<u8>>>);

/// What a request of an [`UploadWriter`] achieved.
enum Step {
    /// The file is stored.
    Finished,
    /// A piece was sent: the session, and the bytes of the buffer Drive does not hold yet.
    Piece {
        /// The bytes Drive did not store.
        rest: Vec<u8>,
        /// The upload session, opened by this request or an earlier one.
        session: Session,
    },
}

/// An upload session.
struct Session {
    /// The session's address.
    address: String,
    /// The id of the folder the file goes in.
    folder: String,
    /// How many bytes Drive holds.
    held: u64,
    /// The file's name.
    name: String,
}

/// Reads one download piece by piece: one version of the file, one piece in memory.
pub struct DownloadReader {
    /// The answer, while no read of it is in flight.
    answer: Option<Response>,
    /// Whether a read of the body failed.
    failed: bool,
    /// How much of `piece` was served.
    offset: usize,
    /// The read in flight.
    pending: Option<Flight<'static, Read>>,
    /// The piece being served.
    piece: Vec<u8>,
}

impl AsyncRead for DownloadReader {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        let this = &mut *self;
        loop {
            if let Some(rest) = this
                .piece
                .get(this.offset..)
                .filter(|rest| !rest.is_empty())
            {
                let count = rest.len().min(buf.len());
                if let (Some(target), Some(source)) = (buf.get_mut(..count), rest.get(..count)) {
                    target.copy_from_slice(source);
                }
                this.offset = this.offset.saturating_add(count);
                return Poll::Ready(Ok(count));
            }
            if this.failed {
                return Poll::Ready(Err(io::Error::other("the download failed")));
            }
            if let Some(pending) = this.pending.as_mut() {
                let (answer, read) = ready!(pending.as_mut().poll(cx));
                this.pending = None;
                match read {
                    Ok(Some(piece)) => {
                        this.answer = Some(answer);
                        this.piece = piece;
                        this.offset = 0;
                    }
                    Ok(None) => return Poll::Ready(Ok(0)),
                    Err(error) => {
                        this.failed = true;
                        return Poll::Ready(Err(error.into()));
                    }
                }
            } else if let Some(mut answer) = this.answer.take() {
                this.pending = Some(Box::pin(async move {
                    let read = answer
                        .chunk()
                        .await
                        .map(|piece| piece.map(|bytes| bytes.to_vec()))
                        .map_err(super::request_failed);
                    (answer, read)
                }));
            } else {
                return Poll::Ready(Ok(0));
            }
        }
    }
}

/// Uploads in pieces of `PIECE_LEN`; `close` stores the file.
pub struct UploadWriter<'bucket> {
    /// The bucket the file goes to.
    bucket: &'bucket GoogleDriveBucket,
    /// The bytes not yet sent, at most `PIECE_LEN`.
    buffer: Vec<u8>,
    /// Whether no request is left to make: closed, or failed.
    closed: bool,
    /// What the request that stores the file waits for.
    condition: Condition,
    /// Whether a request failed.
    failed: bool,
    /// The names of the path.
    names: Vec<String>,
    /// The path, in its lexical form.
    path: PathBuf,
    /// The request in flight.
    pending: Option<Flight<'bucket, Result<Step>>>,
    /// The upload session, once the first piece filled.
    session: Option<Session>,
}

impl UploadWriter<'_> {
    /// Drive the request in flight and record its outcome.
    fn poll_pending(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let Some(pending) = self.pending.as_mut() else {
            return Poll::Ready(Ok(()));
        };
        let outcome = ready!(pending.as_mut().poll(cx));
        self.pending = None;
        match outcome {
            Ok(Step::Finished) => self.closed = true,
            Ok(Step::Piece { rest, session }) => {
                self.buffer = rest;
                self.session = Some(session);
            }
            Err(error) => {
                self.closed = true;
                self.failed = true;
                return Poll::Ready(Err(error.into()));
            }
        }
        Poll::Ready(Ok(()))
    }

    /// Start the request that stores the bytes left and ends the stream.
    fn start_finish(&mut self) {
        let bucket = self.bucket;
        let condition = self.condition.clone();
        let path = self.path.clone();
        let session = self.session.take();
        let tail = mem::take(&mut self.buffer);
        self.pending = Some(Box::pin(async move {
            match session {
                Some(held) => finish_session(bucket, &condition, &held, &tail).await,
                None => bucket
                    .put_now(&path, &tail, &condition)
                    .await
                    .map(|_| Step::Finished),
            }
        }));
    }

    /// Start sending the full buffer as the next piece.
    fn start_piece(&mut self) {
        let bucket = self.bucket;
        let condition = self.condition.clone();
        let names = self.names.clone();
        let session = self.session.take();
        let body = mem::take(&mut self.buffer);
        self.pending = Some(Box::pin(async move {
            send_piece(bucket, &names, &condition, session, body).await
        }));
    }
}

impl AsyncWrite for UploadWriter<'_> {
    fn poll_close(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = &mut *self;
        loop {
            ready!(this.poll_pending(cx))?;
            if this.closed {
                return Poll::Ready(if this.failed {
                    Err(io::Error::other("the upload failed"))
                } else {
                    Ok(())
                });
            }
            this.start_finish();
        }
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.poll_pending(cx)
    }

    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = &mut *self;
        loop {
            ready!(this.poll_pending(cx))?;
            if this.closed {
                return Poll::Ready(Err(io::Error::other("the stream is closed")));
            }
            if this.buffer.len() < PIECE_LEN {
                break;
            }
            this.start_piece();
        }
        let room = PIECE_LEN.saturating_sub(this.buffer.len());
        let count = room.min(buf.len());
        if let Some(chunk) = buf.get(..count) {
            this.buffer.extend_from_slice(chunk);
        }
        Poll::Ready(Ok(count))
    }
}

impl Drop for UploadWriter<'_> {
    fn drop(&mut self) {
        if !self.closed {
            error!(path = %self.path.display(), "a write stream was dropped without close; its bytes are not stored");
        }
    }
}

/// A reader over the file at `path`: one download, read as it arrives.
pub async fn read_stream<'bucket>(
    bucket: &'bucket GoogleDriveBucket,
    path: &Path,
) -> Result<Box<dyn AsyncRead + Send + Unpin + 'bucket>> {
    let (_, names) = split(path)?;
    let found = bucket.existing(&names).await?;
    if found.is_folder() {
        return Err(StorageError::from_kind(ErrorKind::IsADirectory));
    }
    let url = format!("{}/drive/v3/files/{}", bucket.api, found.id);
    let answer = bucket
        .send(|client| {
            client
                .get(&url)
                .query(&[("alt", "media"), ("supportsAllDrives", "true")])
        })
        .await?;
    Ok(Box::new(DownloadReader {
        answer: Some(answer),
        failed: false,
        offset: 0,
        pending: None,
        piece: Vec::new(),
    }))
}

/// A writer that stores its bytes at `path` under `condition` when closed.
pub fn write_stream<'bucket>(
    bucket: &'bucket GoogleDriveBucket,
    path: &Path,
    condition: Condition,
) -> Result<Box<dyn AsyncWrite + Send + Unpin + 'bucket>> {
    let (resolved, names) = split(path)?;
    Ok(Box::new(UploadWriter {
        bucket,
        buffer: Vec::new(),
        closed: false,
        condition,
        failed: false,
        names,
        path: resolved,
        pending: None,
        session: None,
    }))
}

/// The checks of a write, and the request that opens an upload session.
async fn open(
    bucket: &GoogleDriveBucket,
    names: &[String],
    condition: &Condition,
) -> Result<Session> {
    let target = bucket.put_target(names, condition).await?;
    let described = json!({"name": target.name, "parents": [target.folder.id]}).to_string();
    let existing = target.existing.map(|found| found.id);
    let address = bucket.open_session(existing.as_deref(), &described).await?;
    Ok(Session {
        address,
        folder: target.folder.id,
        held: 0,
        name: target.name,
    })
}

/// Send `body` as the next piece, opening the session first when there is none.
async fn send_piece(
    bucket: &GoogleDriveBucket,
    names: &[String],
    condition: &Condition,
    opened: Option<Session>,
    mut body: Vec<u8>,
) -> Result<Step> {
    let mut session = match opened {
        Some(held) => held,
        None => open(bucket, names, condition).await?,
    };
    let first = session.held;
    let sent = u64::try_from(body.len()).unwrap_or(u64::MAX);
    let end = first.saturating_add(sent);
    let range = format!("bytes {first}-{}/*", end.saturating_sub(1));
    let answer = bucket.session_put(&session.address, &range, &body).await?;
    let status = answer.status();
    if status.as_u16() != super::RESUME_INCOMPLETE {
        return Err(StorageError::new(
            ErrorKind::Other,
            format!("the session answered {status} to a piece"),
        ));
    }
    let held = match answer.headers().get("range") {
        None => first,
        Some(value) => value
            .to_str()
            .ok()
            .and_then(|text| text.rsplit_once('-'))
            .and_then(|(_, last)| last.trim().parse::<u64>().ok())
            .map(|last| last.saturating_add(1))
            .ok_or_else(|| {
                StorageError::new(
                    ErrorKind::Other,
                    "the session's Range header is not a range",
                )
            })?,
    };
    if held <= first || held > end {
        return Err(StorageError::new(
            ErrorKind::Other,
            "the session holds none of the piece, or more than it was sent",
        ));
    }
    let stored = usize::try_from(held.saturating_sub(first)).unwrap_or(usize::MAX);
    body.drain(..stored);
    session.held = held;
    Ok(Step::Piece {
        rest: body,
        session,
    })
}

/// Check the condition again, then send the last request of `session` with `tail`.
async fn finish_session(
    bucket: &GoogleDriveBucket,
    condition: &Condition,
    session: &Session,
    tail: &[u8],
) -> Result<Step> {
    if matches!(condition, Condition::Absent | Condition::Matches(_)) {
        let found = bucket.entry_named(&session.folder, &session.name).await?;
        check(condition, found.as_ref())?;
    }
    let first = session.held;
    let total = first.saturating_add(u64::try_from(tail.len()).unwrap_or(u64::MAX));
    let range = if tail.is_empty() {
        format!("bytes */{total}")
    } else {
        format!("bytes {first}-{}/{total}", total.saturating_sub(1))
    };
    let answer = bucket.session_put(&session.address, &range, tail).await?;
    if answer.status().as_u16() == super::RESUME_INCOMPLETE {
        return Err(StorageError::new(
            ErrorKind::Other,
            "the session did not store the file",
        ));
    }
    Ok(Step::Finished)
}
