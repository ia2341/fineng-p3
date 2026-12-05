"""How the scripts in this kit write their output files.

The guarantee: a run either publishes all of its files, or leaves the files of the previous
complete run as they were and writes <script>_failed.txt saying why (if that record can be
written; otherwise the console says it). Rare cases fall outside it:
- a failed run whose files cannot all be put back, for example after a second interruption while
  they are being put back, or because another program holds a file open: an earlier version may
  stay in the previous/ folder of the kept temporary folder, or a newly added file may stay in the
  output folder; the failure record (or the console, if the record cannot be written) names what
  remains;
- a run killed outright while it moves the files.

How it works:
1. During the run every file goes into a new temporary folder inside the output folder,
   .staging_<script>_<random characters>, made for this run only.
2. When the run has finished, each earlier file that will be replaced or removed is checked: it
   must not be read-only or locked by another program (Excel, for example, may lock a file it has
   open).
3. The earlier files are moved into the temporary folder as a backup; then the new files and the
   run record <script>_run.txt are moved into the output folder. The run counts as published once
   the helper has moved every new file into place and marked the run complete; an error after
   that, such as a closed console, writes no failure record.
4. If anything fails before that point, including an interruption (Ctrl-C) between two moves or
   after the last move but before the run is marked complete, the new files are taken out, the
   backups are put back, and <script>_failed.txt records the error (if it can be written;
   otherwise the console says it). What to undo, and what the record says, is read from where the
   files actually are.
5. The temporary folder is deleted at the end, unless it still holds an earlier file that is not
   back in place (the failure record, or the console if the record cannot be written, then says
   where) or a file in it is locked (its path is then printed, and added to the failure record if
   there is one).

Each script owns a fixed list of file names in its output folder (see the README); other files in
the folder are never touched.
"""
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path


def require_finite(name, *values):
    """Stop if any value or array element is not a finite number."""
    import numpy as np   # imported here, so scripts that do not use this function do not need NumPy
    for v in values:
        if not np.all(np.isfinite(np.asarray(v, dtype=float))):
            raise ValueError(f"{name} must be finite numbers (got {v!r})")


def check_replaceable(path):
    """Stop if the earlier file at `path` cannot be replaced."""
    if not path.is_file():
        reason = "it is a folder, not a file"
    elif not os.access(path, os.W_OK):
        reason = "it is read-only"
    else:
        try:
            with open(path, "r+b"):   # opening for writing fails while another program holds the file
                return
        except PermissionError:
            reason = "it is open in another program; if it is open in Excel, close it there"
    raise PermissionError(f"cannot replace {path.name} in {path.parent.name}/: {reason}. "
                          "Nothing was changed; fix this and run again.")


class OutputRun:
    """Use as `with OutputRun(outdir, "script_name", owned_names) as run:`. Write each output file
    to run.path(name); set run.params (a dict) and append lines to run.notes for the run record."""

    def __init__(self, outdir, script, owned):
        self.outdir = Path(outdir)
        self.script = script
        self.record = f"{script}_run.txt"
        self.failure = f"{script}_failed.txt"
        self.owned = tuple(owned) + (self.record, self.failure)
        self.stage = None        # this run's temporary folder, made on entry
        self.new, self.earlier = [], []   # files to publish; earlier files to move aside first
        self.restore_errors = {}          # name -> error, for a file that could not be put back
        self.committed = False   # True once every new file is in the output folder
        self.failure_written = False
        self.written, self.notes, self.params = [], [], {}

    def path(self, name):
        """Where to write the output file `name` during the run."""
        if name not in self.owned:
            raise ValueError(f"{name} is not one of this script's output files")
        if name not in self.written:      # writing the same file twice publishes it once
            self.written.append(name)
        return self.stage / name

    def __enter__(self):
        try:
            self.outdir.mkdir(parents=True, exist_ok=True)
            self.stage = Path(tempfile.mkdtemp(prefix=f".staging_{self.script}_", dir=self.outdir))
        except OSError as e:
            self._fail(f"could not prepare the output folder: {type(e).__name__}: {e}")
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:          # the run failed before publishing: publish nothing
                self._fail(f"{exc_type.__name__}: {exc}")
                return False                  # the error still stops the script
            try:
                self._publish()
            except BaseException as e:
                if self.committed:            # the files are published; only a later step failed
                    self._say(f"the new files were published (see {self.record}); "
                              "the error below came after that")
                else:
                    self._fail(f"{type(e).__name__}: {e}")
                raise
            return False
        finally:
            self._clean_up()

    def _clean_up(self):
        """Delete this run's temporary folder (only that folder); say so if it cannot be deleted."""
        if self.stage is None:
            return
        backup = self.stage / "previous"
        if not self.committed and backup.is_dir() and any(backup.iterdir()):
            if not self.failure_written:      # otherwise the failure record already says where
                self._say(f"Earlier files that are not back in place are kept in {backup}.")
            return                            # never delete an earlier file not confirmed restored
        shutil.rmtree(self.stage, ignore_errors=True)
        if self.stage.exists():
            note = (f"The temporary folder {self.stage} could not be deleted (a file in it may "
                    "be open in another program); delete it by hand.")
            self._say(note)
            if self.failure_written:
                try:
                    with open(self.outdir / self.failure, "a", encoding="utf-8") as f:
                        f.write(note + "\n")
                except OSError:
                    pass

    @staticmethod
    def _say(*args):
        """Print to the console. A console error (a closed pipe, say) is ignored: it must not
        change what happens to the files, or hide the error that stopped the run."""
        try:
            print(*args)
        except OSError:
            pass

    def _publish(self):
        out = self.outdir
        new = self.written + [self.record]
        stale = sorted(n for n in self.owned if n not in new and (out / n).is_file())
        lines = self._header() + ["written by this run: " + ", ".join(self.written),
                                  "removed (left by an earlier run): " + (", ".join(stale) or "none")] + self.notes
        (self.stage / self.record).write_text("\n".join(lines) + "\n", encoding="utf-8")

        earlier = [n for n in new if (out / n).exists()] + stale
        for n in earlier:                     # check everything before changing anything
            check_replaceable(out / n)
        backup = self.stage / "previous"
        backup.mkdir()
        self.new, self.earlier, n = new, earlier, None
        try:
            for n in earlier:                 # earlier files into the backup
                os.replace(out / n, backup / n)
            for n in new:                     # new files into the output folder
                os.replace(self.stage / n, out / n)
            self.committed = True
        except BaseException as e:
            self._put_back()
            if isinstance(e, OSError):
                raise OSError(f"could not move {n} ({e}); if it is open in another program such as "
                              "Excel, close it there and run again") from e
            raise
        for n in stale:
            self._say(f"removed {n}: it was left by an earlier run and this run does not write it")
        self._say("written:", ", ".join(self.written), "in", out.name + "/")
        self._say(f"run record: {self.record} in {out.name}/")

    def _put_back(self):
        """Undo a publication that failed part-way. What to undo is read from where the files
        are, not from a list kept during the moves, so a move just before an interruption is
        undone too."""
        out, backup = self.outdir, self.stage / "previous"
        for n in self.new:                    # a new file has left the stage only if it was placed
            placed = (not (self.stage / n).exists() and (out / n).exists()
                      and (n not in self.earlier or (backup / n).exists()))
            if placed:
                try:
                    (out / n).unlink()
                except OSError as e:
                    self.restore_errors[n] = str(e)
        for n in self.earlier:                # every earlier file found in the backup goes back
            if (backup / n).exists():
                try:
                    os.replace(backup / n, out / n)
                except OSError as e:
                    self.restore_errors[n] = str(e)

    def _not_restored(self):
        """After a failed publication, read from where the files are now: earlier files not back
        in place, and new files left in the output folder."""
        if self.committed or self.stage is None:
            return [], [], []
        out, backup = self.outdir, self.stage / "previous"
        tag = lambda n: f"{n} ({self.restore_errors[n]})" if n in self.restore_errors else n
        kept = [tag(n) for n in self.earlier if (backup / n).exists()]
        missing = [n for n in self.earlier if not (backup / n).exists() and not (out / n).exists()]
        new = [tag(n) for n in self.new if n not in self.earlier and (out / n).exists()]
        return kept, missing, new

    def _header(self):
        return [f"{self.script}.py, run at {datetime.now().isoformat(timespec='seconds')}",
                "parameters: " + ", ".join(f"{k} = {v}" for k, v in self.params.items()),
                "options: " + (" ".join(sys.argv[1:]) or "none")]

    def _fail(self, reason):
        """Write <script>_failed.txt and say on the console what happened."""
        kept, missing, new = self._not_restored()
        outcome = ""
        if kept:
            outcome += (f"Some earlier files are not back in place: {'; '.join(kept)}. "
                        f"Their earlier versions are kept in {self.stage / 'previous'}. ")
        if missing:
            outcome += f"Earlier files missing: {', '.join(missing)}. "
        if new:
            outcome += ("New files that could not be taken out of the output folder: "
                        f"{'; '.join(new)}. ")
        outcome = outcome.strip() or "The files from the previous complete run, if any, are unchanged."
        try:
            (self.outdir / self.failure).write_text(
                "\n".join(self._header() + [f"FAILED: {reason}", outcome]) + "\n", encoding="utf-8")
            self.failure_written = True
            note = f"See {self.failure} in {self.outdir.name}/."
        except OSError as e:
            note = f"The failure record could not be written either ({e})."
        self._say(f"this run failed ({reason.split(':')[0]}). {outcome} {note}")
