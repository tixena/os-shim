# os-shim

[![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/eburgos/badge.svg)](https://hub.xerj.org/contributors/eburgos)

A mockable layer between Rust code and the machine it runs on. Code written against os-shim's traits runs on the real system in production and on an in-memory twin in tests, with no filesystem, server or clock to set up.

| Piece | Real implementation | In-memory twin | Feature |
|---|---|---|---|
| Environment, files, folders, temporary directories (`System`) | `RealSystem` | `MemorySystem` | always |
| Whether a process is alive (`System::is_pid_alive`) | `RealSystem` | `MemorySystem::with_pid` | `process` |
| Zip archives of a tree, and trees loaded from archives | `archive`, `System::to_zip_*` | the same, over `MemorySystem` | `zip` |
| Files and folders in a bucket (`Bucket`) | `DiskBucket`; `MinioBucket`, `S3Bucket` for S3-compatible stores; `GoogleDriveBucket` for a Google Drive folder | `MemoryBucket` | always; `minio`, `s3`, `gdrive` for the three clients |

No feature is on by default. os-shim needs Rust 1.89 or newer; the `minio` and `s3` features need 1.94.1, because of the AWS crates. The `gdrive` feature builds with 1.89.

## The system

```rust
use os_shim::System;
use os_shim::mock::MemorySystem;
use std::path::Path;

async fn config_path(system: &dyn System) -> os_shim::error::Result<String> {
    let home = system.env_var("HOME").map_err(std::io::Error::other)?;
    system.read_to_string(&Path::new(&home).join(".app.toml")).await
}

let system = MemorySystem::new()
    .with_env("HOME", "/home/user")?
    .with_file("/home/user/.app.toml", b"debug = true")?;
assert_eq!(config_path(&system).await?, "debug = true");
```

In production the same function takes `&os_shim::real::RealSystem::new()`, which reads `std::env` and keeps its files on the local disk. Every file operation is async and is carried out by the bucket the system holds: `RealSystem::with_bucket` and `MemorySystem::with_bucket` hold any other. `System` covers environment variables, the current directory and executable, reading, writing, appending, copying, renaming and removing files, removing a file only while it still has the revision token the caller read, folders and their walks, metadata, temporary directories that are removed on drop and live on local storage whatever the bucket is, the current time, and an async wait that `RealSystem` spends on a thread of its own, with no runtime, and `MemorySystem` answers by moving its clock. `MemorySystem`'s clock starts at the Unix epoch; `with_now` sets it, `advance` moves it forward, and each file `MemorySystem` writes takes its modification time from it.

## Zip archives (`zip`)

```rust
use os_shim::System;
use os_shim::mock::MemorySystem;
use std::io::Cursor;
use std::path::Path;

let system = MemorySystem::new().with_file("/project/src/main.rs", b"fn main() {}")?;
let archive = system.to_zip_vec(Path::new("/project")).await?;

let loaded = MemorySystem::from_zip_reader(Cursor::new(archive))?;
assert_eq!(loaded.read_to_string(Path::new("/src/main.rs")).await?, "fn main() {}");
```

`System::to_zip_stream`, `to_zip_vec` and `to_zip_writer` archive a tree. `archive::load_zip` loads an archive from a stream, `archive::load_zip_seekable` from a seekable reader, including archives whose entries carry data descriptors. `archive::ZipStreamWriter` writes an archive one entry at a time into a sink that cannot seek. The `System` methods and the two `load_zip` functions are async and stream through a fixed buffer; `MemorySystem::from_zip_reader` and `from_zip_stream` are synchronous.

`archive::to_zip_writer` takes a `ZipOptions`, for a format whose readers look at the archive's bytes, such as an Office file. `with_directories(false)` leaves out directory entries, `with_zip64(Zip64::WhenNeeded)` keeps zip64 to files of two gibibytes or more, `with_first_entries` names the files that come first, and `with_fixed_time` gives every entry one time and one host, so the same tree gives the same bytes. The defaults are the archive the `System` methods write.

## Buckets

A `Bucket` holds files and folders, each put and delete under an optional condition. `Bucket`, `DiskBucket` and `MemoryBucket` are in every build. `MinioBucket` needs the `minio` feature, `S3Bucket` needs `s3`, `GoogleDriveBucket` needs `gdrive`, and `BlockingBucket` needs any of the three.

| `Condition` | A put or delete goes ahead only if |
|---|---|
| `None` | always |
| `Absent` | nothing is at the path |
| `Matches(token)` | the file at the path still has this revision token |

A failed `Absent` is an error whose `kind()` is `ErrorKind::AlreadyExists`, a failed `Matches` is `ErrorKind::PreconditionFailed`, and a missing file is `ErrorKind::NotFound`.

```rust
use os_shim::bucket::{BlockingBucket, Condition, MemoryBucket};
use os_shim::error::ErrorKind;
use std::path::Path;

let bucket = BlockingBucket::new(MemoryBucket::default())?;
let task = Path::new("/task.md");

let first = bucket.put(task, b"# Task\n", &Condition::Absent)?;
let refused = bucket.put(task, b"# Other\n", &Condition::Absent);
assert_eq!(refused.unwrap_err().kind(), ErrorKind::AlreadyExists);

let second = bucket.put(task, b"# Done\n", &Condition::Matches(first.clone()))?;
let stale = bucket.delete(task, &Condition::Matches(first));
assert_eq!(stale.unwrap_err().kind(), ErrorKind::PreconditionFailed);

bucket.delete(task, &Condition::Matches(second))?;
assert_eq!(bucket.get(task).unwrap_err().kind(), ErrorKind::NotFound);
```

The clients reach a server through AWS's SDK, `aws-sdk-s3`, and send each request once unless `with_max_attempts` on the configuration allows more. A write or a delete repeated after the store applied it, with its answer lost, refuses itself: `Condition::Absent` ends in `AlreadyExists` and `Condition::Matches` in `PreconditionFailed`. A stream's `close` that repeats its completion can answer `NotFound` when the store no longer knows the upload, or `PreconditionFailed` under `Condition::Matches`.

- `MinioBucket` (`minio`) talks to a server that speaks MinIO's API, such as MinIO or RustFS, with path-style addressing. Some of these servers ignore `If-Match` on a delete, so a conditional delete reads the object's tag first and sends `If-Match` as well.
- `S3Bucket` (`s3`) talks to AWS S3, which checks `If-Match` on a delete itself.

On both, a folder is an empty object whose key ends in `/`. `create_folder` writes one for each missing level, and a put needs its parent folder, so every put also sends list requests. `put_with_folders` puts a file under folders that do not exist, for a caller that does not create its folders; when the parent is missing it costs the first put's listing, `create_folder`'s listing of each level and one marker per missing level, then the second put's listing. `get_range` reads part of a file: one `GetObject` with a `Range` header and no `HEAD` for a file that exists, an empty answer for a range that starts at or past the end, and for a `length` of 0 one `HEAD` on a file; a missing path or a folder costs the requests `get` sends to tell them apart. A folder another program made only by writing keys below it disappears with its last key. When a file and a folder share a path, the file wins: listings leave the folder out.

`read_stream`, `write_stream` and `append_stream` move a file in parts of 8 MiB, holding one part in memory at a time. A written file appears when its writer closes; a writer dropped without `close` logs an error and stores nothing. `copy` and `rename` run on the server.

```rust
use os_shim::bucket::{BlockingBucket, MinioBucket, MinioConfig};

let config = MinioConfig::new(
    "http://127.0.0.1:9000".to_owned(),
    "us-east-1".to_owned(),
    "notes".to_owned(),
    std::env::var("AWS_ACCESS_KEY_ID")?,
    std::env::var("AWS_SECRET_ACCESS_KEY")?,
);
let bucket = BlockingBucket::new(MinioBucket::new(config))?;
```

`S3Config::new(region, bucket, access_key, secret_key)` builds an `S3Bucket` the same way. `with_prefix` on either configuration puts every key under a prefix. Both configurations print the secret key as `<redacted>` in `Debug`. `ensure` on either client creates the bucket when it does not exist; `S3Bucket::ensure` makes it private and takes an optional KMS key to encrypt it with. `reachable` on either client sends one `HEAD` on the bucket: it answers `Ok` when the bucket answers, `NotFound` when the bucket does not exist and `Unavailable` when the server cannot be reached. `head` on `/` sends no request.

### Google Drive

`GoogleDriveBucket` (`gdrive`) is one folder of Google Drive as a bucket. The folder is given by its id, the last part of its address in a browser, and `/` is that folder. It talks to Drive's HTTP API through `reqwest`.

```rust
use os_shim::bucket::BlockingBucket;
use os_shim::bucket::google_drive::{GoogleDriveBucket, GoogleDriveConfig, GoogleDriveCredential};

let credential = GoogleDriveCredential::ServiceAccountKey(std::fs::read_to_string("key.json")?);
let config = GoogleDriveConfig::new(std::env::var("DRIVE_FOLDER_ID")?, credential).with_max_attempts(4);
let bucket = BlockingBucket::new(GoogleDriveBucket::new(config))?;
```

The credential is the text of a service account's JSON key file, or `GoogleDriveCredential::RefreshToken` with a person's refresh token and the OAuth client it was given to. The bucket gets its access tokens from Google by itself and asks for the permission `https://www.googleapis.com/auth/drive`. The sign-in in a browser that produces a refresh token is the program's own step. A service account cannot own files, so its folder must be in a shared drive, shared with the account's email address; there it needs the Manager role, the only one Google lets remove a file for good. Both types print their secrets as `<redacted>` in `Debug`. There is no `ensure`: the folder must exist.

Drive differs from an S3 store in ways the bucket cannot hide:

- **A call walks its path.** Drive finds a child by name only through a listing, so every call first sends one listing per name of its path, and keeps no ids between calls. Google prices a listing at 100 quota units, a download at 200 and a write at 50, and gives one credential 325,000 units a minute: a `get` of `/a/b/c/d.pdf` costs 600.
- **A condition is two steps.** Drive has no conditional request, so a put or a delete under a condition reads the file's revision id and then writes. Two callers at once can both pass. `guarantees()` holds none of `ConditionalWriteInOneStep`, `CreateOnlyWriteInOneStep` and `ConditionalDeleteInOneStep`; check before you build a lock on it.
- **Two files can share a name.** When a folder holds several entries of one name, the oldest is the entry and the others are not seen. Two puts under `Condition::Absent` at once can leave such a pair.
- **Some items do not exist for the bucket.** Documents made in Google's own editors (Docs, Sheets, Slides and the like), shortcuts, items in the trash, and items whose name holds a `/` are not listed, and no path reaches them. Every uploaded file, of any type, is a file.
- **A removal is for good.** Nothing goes to the Drive trash, and `remove_folder` removes everything below the folder, the items the bucket does not show included.

`rename` is one request, for a file or for a folder with everything in it, and `copy` runs on Drive. `read_stream` reads one download piece by piece; `write_stream` sends a file above 8 MiB in pieces of 8 MiB and holds one. `with_max_attempts` repeats a request Google asks to be sent again (a rate limit, a 5xx, no answer), after a wait that doubles from 1 second to 32. `reachable` reads the root folder once.

`BlockingBucket` runs each call on a tokio runtime of its own, so synchronous code needs no runtime; calling it from inside a tokio runtime panics. The `Bucket` trait itself is public and asynchronous code awaits the clients directly. A bucket example:

```rust
use os_shim::bucket::{Bucket as _, Condition, MemoryBucket};
use std::path::Path;

let bucket = MemoryBucket::default();
bucket.create_folder(Path::new("/notes")).await?;
let token = bucket.put(Path::new("/notes/a.md"), b"a", &Condition::None).await?;
assert_eq!(bucket.get(Path::new("/notes/a.md")).await?.1, token);
```

A program that picks its backend at run time holds an `Arc<dyn Bucket>`.

### What each backend promises

Backends differ in what they can promise. `guarantees()` on a `Bucket` or a `System` gives the set this one holds:

```rust
use os_shim::bucket::{Bucket as _, Guarantee, MemoryBucket};

let bucket = MemoryBucket::default();
assert!(bucket.guarantees().contains(Guarantee::FolderRenameIsAtomic));
```

`DiskBucket` and `MemoryBucket` hold most of them, such as `FileRenameIsAtomic`, `DroppedWriterKeepsBytes` and `RenameKeepsModificationTime`. On the disk, a rename is atomic only within one file system, and the conditional checks are one step only among callers of os-shim, under an advisory lock. `MinioBucket` and `S3Bucket` hold `ConditionalWriteInOneStep`, `CreateOnlyWriteInOneStep` and `EmptyFoldersExist`, and `S3Bucket` also holds `ConditionalDeleteInOneStep`. A rename on either of those two is a copy and then a delete, so it is not atomic and the file takes the time of the copy. `GoogleDriveBucket` holds `EmptyFoldersExist`, `FileRenameIsAtomic` and `FolderRenameIsAtomic`, and none of the conditional ones.

## Tests

The in-memory twins are held to their real counterparts by parity tests: the same sequence of operations runs against both and must give the same answers. The `System` sequences run on the real filesystem in the ordinary test run. On a server, on AWS or on Google Drive, they and the bucket sequences run only when asked:

| Recipe | Runs |
|---|---|
| `just all` | formatting, clippy and tests for every combination of features, and the build |
| `just test-slow` | the tests too expensive for every run, such as a four-gibibyte zip64 archive |
| `just test-minio` | the parity tests on `MinioBucket`, against a RustFS server in a container it starts and removes (needs docker) |
| `just test-s3` | the parity tests on `S3Bucket`, against the AWS bucket named by `OS_SHIM_S3_REGION` and `OS_SHIM_S3_BUCKET`, with `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`; one test creates and deletes a bucket in `OS_SHIM_S3_ENSURE_REGION`, encrypted with `OS_SHIM_S3_KMS_KEY_ARN` |
| `just test-google-drive` | the parity tests on `GoogleDriveBucket`, against the Google Drive folder named by `OS_SHIM_GOOGLE_DRIVE_ROOT_FOLDER_ID`, with `OS_SHIM_GOOGLE_DRIVE_SERVICE_ACCOUNT_KEY_FILE`, or with `OS_SHIM_GOOGLE_DRIVE_CLIENT_ID`, `OS_SHIM_GOOGLE_DRIVE_CLIENT_SECRET` and `OS_SHIM_GOOGLE_DRIVE_REFRESH_TOKEN`; it works in the folders `os-shim-tests` and `os-shim-system-tests` and leaves them empty |

## License

MIT
