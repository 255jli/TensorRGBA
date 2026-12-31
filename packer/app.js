"use strict";

      const MAX_FILE_BYTES = 50 * 1024 * 1024;
      const WARN_FILE_BYTES = 20 * 1024 * 1024;
      const MAX_PNG_BYTES = 75 * 1024 * 1024;

      const elements = {
        packDrop: document.getElementById("packDrop"),
        layoutSelect: document.getElementById("layoutSelect"),
        packInput: document.getElementById("packInput"),
        packFile: document.getElementById("packFile"),
        packButton: document.getElementById("packButton"),
        downloadPngButton: document.getElementById("downloadPngButton"),
        packedDetails: document.getElementById("packedDetails"),
        pngDownloadName: document.getElementById("pngDownloadName"),
        unpackDrop: document.getElementById("unpackDrop"),
        unpackInput: document.getElementById("unpackInput"),
        unpackFile: document.getElementById("unpackFile"),
        unpackButton: document.getElementById("unpackButton"),
        downloadFileButton: document.getElementById("downloadFileButton"),
        restoredDownloadName: document.getElementById("restoredDownloadName"),
        restoreDetails: document.getElementById("restoreDetails"),
        status: document.getElementById("status"),
        sourceHashEntry: document.getElementById("sourceHashEntry"),
        sourceHashName: document.getElementById("sourceHashName"),
        sourceHashValue: document.getElementById("sourceHashValue"),
        copySourceHash: document.getElementById("copySourceHash"),
        restoredHashEntry: document.getElementById("restoredHashEntry"),
        restoredHashName: document.getElementById("restoredHashName"),
        restoredHashValue: document.getElementById("restoredHashValue"),
        copyRestoredHash: document.getElementById("copyRestoredHash"),
        hashPlaceholder: document.getElementById("hashPlaceholder"),
      };

      let selectedFile = null;
      let selectedUnpackFile = null;
      let packedBlob = null;
      let restoredBlob = null;
      let packedName = "file.png";
      let restoredName = "restored.bin";
      let sourceSha256 = "";
      let restoredSha256 = "";

      function setStatus(message, kind = "") {
        elements.status.textContent = message;
        elements.status.className = `status ${kind}`.trim();
      }

      function formatBytes(size) {
        const kibibytes = Math.round(size / 1024)
          .toString()
          .replace(/\B(?=(\d{3})+(?!\d))/g, " ");
        return `${(size / (1024 * 1024)).toFixed(3)} MiB / ${kibibytes} KiB`;
      }

      function packedPngName(filename) {
        const extensionStart = filename.lastIndexOf(".");
        const name = extensionStart > 0 ? filename.slice(0, extensionStart) : filename;
        return `${name}.png`;
      }

      function setSelection(file, purpose) {
        if (!file) return;
        if (purpose === "pack") {
          selectedFile = file;
          packedBlob = null;
          sourceSha256 = "";
          elements.sourceHashEntry.hidden = true;
          elements.sourceHashValue.textContent = "";
          elements.hashPlaceholder.hidden = Boolean(restoredSha256);
          elements.downloadPngButton.disabled = true;
          elements.packedDetails.textContent = "No PNG created yet.";
          packedName = packedPngName(file.name);
          elements.pngDownloadName.value = packedName;
          elements.pngDownloadName.disabled = false;
          elements.packButton.disabled = file.size > MAX_FILE_BYTES;
          elements.packFile.textContent =
            file.size > MAX_FILE_BYTES
              ? `${file.name} (${formatBytes(file.size)}) — exceeds the 50 MiB browser limit.`
              : `${file.name} (${formatBytes(file.size)})${file.size >= WARN_FILE_BYTES ? " — large file; processing may use substantial memory." : ""}`;
          if (file.size > MAX_FILE_BYTES) {
            setStatus(
              "The browser packer refuses files larger than 50 MiB.",
              "error",
            );
          } else {
            setStatus("Ready to pack. Click Pack to PNG to continue.");
          }
          return;
        }

        restoredBlob = null;
        elements.restoreDetails.textContent = "No file restored yet.";
        restoredSha256 = "";
        elements.restoredHashEntry.hidden = true;
        elements.restoredHashValue.textContent = "";
        elements.hashPlaceholder.hidden = Boolean(sourceSha256);
        elements.downloadFileButton.disabled = true;
        elements.restoredDownloadName.value = file.name.replace(/\.png$/i, "");
        elements.restoredDownloadName.disabled = true;
        selectedUnpackFile = file;
        elements.unpackButton.disabled = file.size > MAX_PNG_BYTES;
        elements.unpackFile.textContent =
          file.size > MAX_PNG_BYTES
            ? `${file.name} (${formatBytes(file.size)}) — exceeds the 75 MiB PNG input limit.`
            : `${file.name} (${formatBytes(file.size)})`;
        setStatus(
          file.size > MAX_PNG_BYTES
            ? "PNG files over 75 MiB cannot be restored in the browser."
            : "Ready to verify and restore.",
          file.size > MAX_PNG_BYTES ? "error" : "",
        );
      }

      function connectDropzone(zone, input, purpose) {
        zone.addEventListener("click", (event) => {
          if (event.target !== input) input.click();
        });
        zone.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            input.click();
          }
        });
        input.addEventListener("change", () => {
          setSelection(input.files[0], purpose);
        });
        for (const eventName of ["dragenter", "dragover"]) {
          zone.addEventListener(eventName, (event) => {
            event.preventDefault();
            zone.classList.add("dragover");
          });
        }
        for (const eventName of ["dragleave", "drop"]) {
          zone.addEventListener(eventName, (event) => {
            event.preventDefault();
            zone.classList.remove("dragover");
          });
        }
        zone.addEventListener("drop", (event) => {
          setSelection(event.dataTransfer.files[0], purpose);
        });
      }

      connectDropzone(elements.packDrop, elements.packInput, "pack");
      connectDropzone(elements.unpackDrop, elements.unpackInput, "unpack");

      function showHash(entry, filename, value, nameElement, valueElement) {
        nameElement.textContent = filename;
        valueElement.textContent = value;
        entry.hidden = false;
        elements.hashPlaceholder.hidden = true;
      }

      async function copyHash(value, button) {
        try {
          await navigator.clipboard.writeText(value);
          const previousText = button.textContent;
          button.textContent = "Copied";
          setTimeout(() => {
            button.textContent = previousText;
          }, 1200);
        } catch (error) {
          setStatus(`Could not copy SHA-256: ${error.message}`, "error");
        }
      }

      elements.copySourceHash.addEventListener("click", () => {
        if (sourceSha256) return copyHash(sourceSha256, elements.copySourceHash);
      });

      elements.copyRestoredHash.addEventListener("click", () => {
        if (restoredSha256) {
          return copyHash(restoredSha256, elements.copyRestoredHash);
        }
      });

      function download(blob, filename) {
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }

      function getDownloadName(input, fallback) {
        const name = input.value.trim().replace(/[\\/]/g, "_");
        return name || fallback;
      }

      elements.downloadPngButton.addEventListener("click", () => {
        if (packedBlob) {
          packedName = getDownloadName(elements.pngDownloadName, packedName);
          download(packedBlob, packedName);
        }
      });

      elements.unpackButton.addEventListener("click", async () => {
        if (!selectedUnpackFile) return;
        elements.unpackButton.disabled = true;
        try {
          const result = await window.TensorRGBAContainer.restore(
            selectedUnpackFile,
            (rows, total) => setStatus(`Decoding PNG rows ${rows}/${total}…`),
          );
          restoredBlob = new Blob([result.bytes], {
            type: "application/octet-stream",
          });
          restoredName = result.name;
          elements.restoredDownloadName.value = restoredName;
          elements.restoredDownloadName.disabled = false;
          elements.downloadFileButton.disabled = false;
          elements.restoreDetails.textContent =
            `${restoredName} (${formatBytes(result.bytes.length)})`;
          restoredSha256 = result.digest;
          showHash(
            elements.restoredHashEntry,
            restoredName,
            restoredSha256,
            elements.restoredHashName,
            elements.restoredHashValue,
          );
          setStatus(`SHA-256 verified: ${result.digest}`, "success");
        } catch (error) {
          setStatus(error.message, "error");
        } finally {
          elements.unpackButton.disabled =
            !selectedUnpackFile || selectedUnpackFile.size > MAX_PNG_BYTES;
        }
      });

      elements.downloadFileButton.addEventListener("click", () => {
        if (restoredBlob) {
          restoredName = getDownloadName(
            elements.restoredDownloadName,
            restoredName,
          );
          download(restoredBlob, restoredName);
        }
      });

      elements.pngDownloadName.addEventListener("input", () => {
        if (packedBlob) {
          elements.packedDetails.textContent = `${getDownloadName(elements.pngDownloadName, packedName)} (${formatBytes(packedBlob.size)})`;
        }
      });

      elements.packButton.addEventListener("click", async () => {
        if (!selectedFile) return;
        elements.packButton.disabled = true;
        try {
          const packed = await window.TensorRGBAEncoder.packFile(
            selectedFile,
            elements.layoutSelect.value,
            (message) => setStatus(message),
          );
          packedBlob = packed.blob;
          packedName = packedPngName(selectedFile.name);
          elements.downloadPngButton.disabled = false;
          elements.packedDetails.textContent = `${elements.pngDownloadName.value.trim() || packedName} (${formatBytes(packedBlob.size)})`;
          sourceSha256 = packed.sourceSha256;
          showHash(
            elements.sourceHashEntry,
            selectedFile.name,
            sourceSha256,
            elements.sourceHashName,
            elements.sourceHashValue,
          );
          setStatus("File packed successfully.", "success");
        } catch (error) {
          setStatus(error.message, "error");
        } finally {
          elements.packButton.disabled =
            !selectedFile || selectedFile.size > MAX_FILE_BYTES;
        }
      });
