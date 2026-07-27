const form = document.getElementById("detect-form");
const imageInput = document.getElementById("image-input");
const queryInput = document.getElementById("query-input");
const tileGridInput = document.getElementById("tile-grid-input");
const submitButton = document.getElementById("submit-button");
const statusEl = document.getElementById("status");
const originalImageEl = document.getElementById("original-image");
const resultImageEl = document.getElementById("result-image");
const candidateListEl = document.getElementById("candidate-list");
const metaEl = document.getElementById("meta");
const samNoteEl = document.getElementById("sam-note");
const resultModalEl = document.getElementById("result-modal");
const modalImageEl = document.getElementById("modal-image");
const modalCloseEl = document.getElementById("modal-close");

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle("error", isError);
}

function setSamNote(maskEnabled) {
  samNoteEl.hidden = false;
  samNoteEl.classList.toggle("inactive", !maskEnabled);
  samNoteEl.textContent = maskEnabled
    ? "✂️ SAM（Segment Anything）で物の輪郭まで検出しています。"
    : "□ 今は四角い枠だけで検出しています（SAMは使っていません）。";
}

function cleanLabel(label) {
  return label.replace(/^(a|an)\s+/i, "");
}

function closeModal() {
  resultModalEl.hidden = true;
}

function openModal() {
  if (!resultImageEl.src) {
    return;
  }

  modalImageEl.src = resultImageEl.src;
  resultModalEl.hidden = false;
}

function clearResults() {
  candidateListEl.innerHTML = "";
  resultImageEl.removeAttribute("src");
  metaEl.textContent = "";
  closeModal();
}

function renderCandidates(candidates) {
  candidateListEl.innerHTML = "";

  if (!candidates.length) {
    const item = document.createElement("li");
    item.textContent = "見つかりませんでした。ことばや分割数を変えて試してみてください。";
    candidateListEl.appendChild(item);
    return;
  }

  candidates.forEach((candidate, index) => {
    const item = document.createElement("li");
    const percent = Math.round(candidate.score * 100);
    item.textContent = `${index + 1}. ${cleanLabel(candidate.label)}（自信度 ${percent}%）`;
    candidateListEl.appendChild(item);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearResults();

  const file = imageInput.files[0];
  if (!file) {
    setStatus("さがす画像を選んでください。", true);
    return;
  }

  originalImageEl.src = URL.createObjectURL(file);
  submitButton.disabled = true;
  setStatus("AIがさがしています…（はじめての検索は少し時間がかかります）");

  try {
    const formData = new FormData();
    formData.append("image", file);
    formData.append("query", queryInput.value);
    formData.append("tile_grid", tileGridInput.value);

    const response = await fetch("/api/detect", {
      method: "POST",
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "うまくさがせませんでした。");
    }

    resultImageEl.src = `data:image/png;base64,${payload.result_image_base64}`;
    metaEl.textContent = `検索ワード: ${payload.query.normalized} ｜ 分割数: ${payload.tile_grid}×${payload.tile_grid}`;
    setSamNote(payload.mask_enabled);
    renderCandidates(payload.candidates);
    setStatus(
      payload.candidates.length
        ? `見つかりました！${payload.candidates.length} 件表示しています。`
        : "見つかりませんでした。"
    );
  } catch (error) {
    console.error(error);
    setStatus(error.message || "うまくさがせませんでした。もう一度お試しください。", true);
  } finally {
    submitButton.disabled = false;
  }
});

resultImageEl.addEventListener("click", () => {
  openModal();
});

modalCloseEl.addEventListener("click", () => {
  closeModal();
});

resultModalEl.addEventListener("click", (event) => {
  if (event.target === resultModalEl) {
    closeModal();
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !resultModalEl.hidden) {
    closeModal();
  }
});
