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
const resultModalEl = document.getElementById("result-modal");
const modalImageEl = document.getElementById("modal-image");
const modalCloseEl = document.getElementById("modal-close");

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle("error", isError);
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
    item.textContent = "候補が見つかりませんでした。検索語、閾値、タイル分割を見直してください。";
    candidateListEl.appendChild(item);
    return;
  }

  candidates.forEach((candidate) => {
    const item = document.createElement("li");
    const { label, score, bbox, source_tile: sourceTile } = candidate;
    item.textContent =
      `候補${candidateListEl.childElementCount + 1}: ${label} | score=${score.toFixed(3)} | bbox=(${bbox.x1.toFixed(1)}, ${bbox.y1.toFixed(1)}, ${bbox.x2.toFixed(1)}, ${bbox.y2.toFixed(1)}) | tile=${sourceTile}`;
    candidateListEl.appendChild(item);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearResults();

  const file = imageInput.files[0];
  if (!file) {
    setStatus("画像ファイルを選択してください。", true);
    return;
  }

  originalImageEl.src = URL.createObjectURL(file);
  submitButton.disabled = true;
  setStatus("推論を実行しています。初回はモデル読み込みのため時間がかかることがあります。");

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
      throw new Error(payload.detail || "検出に失敗しました。");
    }

    resultImageEl.src = `data:image/png;base64,${payload.result_image_base64}`;
    metaEl.textContent =
      `正規化クエリ: ${payload.query.normalized} | タイル分割: ${payload.tile_grid}x${payload.tile_grid} | 画像サイズ: ${payload.width}x${payload.height}`;
    renderCandidates(payload.candidates);
    setStatus(`完了しました。${payload.candidates.length} 件の候補を表示しています。`);
  } catch (error) {
    setStatus(error.message || "不明なエラーが発生しました。", true);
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
