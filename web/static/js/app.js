/**
 * 以图搜图系统 — 前端交互
 */
(function() {
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const selectBtn = document.getElementById('selectBtn');
    const previewArea = document.getElementById('previewArea');
    const previewImg = document.getElementById('previewImg');
    const previewFilename = document.getElementById('previewFilename');
    const searchBtn = document.getElementById('searchBtn');
    const resetBtn = document.getElementById('resetBtn');
    const loading = document.getElementById('loading');
    const errorMsg = document.getElementById('errorMsg');
    const resultSection = document.getElementById('resultSection');
    const resultCount = document.getElementById('resultCount');
    const resultGrid = document.getElementById('resultGrid');

    let selectedFile = null;

    // --- 选择图片 ---
    selectBtn.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // --- 拖拽上传 ---
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // --- 处理文件 ---
    function handleFile(file) {
        // 校验类型
        const validTypes = ['.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif', '.tiff', '.tif', '.jfif'];
        const ext = '.' + file.name.split('.').pop().toLowerCase();
        if (!validTypes.includes(ext)) {
            showError('不支持的文件格式，仅支持 JPG/PNG/BMP/WebP/GIF/TIFF/JFIF');
            return;
        }
        // 校验大小
        if (file.size > 10 * 1024 * 1024) {
            showError('文件大小超出限制（最大 10MB）');
            return;
        }

        selectedFile = file;
        hideError();

        // 预览
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src = e.target.result;
            previewFilename.textContent = file.name + ' (' + (file.size / 1024).toFixed(1) + ' KB)';
            uploadArea.style.display = 'none';
            previewArea.style.display = 'block';
        };
        reader.readAsDataURL(file);
    }

    // --- 重新选择 ---
    resetBtn.addEventListener('click', () => {
        selectedFile = null;
        previewArea.style.display = 'none';
        uploadArea.style.display = 'block';
        fileInput.value = '';
        resultSection.style.display = 'none';
        hideError();
    });

    let lastForceApi = false;

    // --- 重新检索（强制调 API）---
    async function doSearch(forceApi) {
        if (!selectedFile) return;
        lastForceApi = forceApi;

        hideError();
        resultSection.style.display = 'none';
        previewArea.style.display = 'none';
        loading.style.display = 'block';

        const formData = new FormData();
        formData.append('image', selectedFile);
        if (forceApi) formData.append('force_api', 'true');

        try {
            const resp = await fetch('/api/search_v2', { method: 'POST', body: formData });
            const data = await resp.json();

            loading.style.display = 'none';
            previewArea.style.display = 'block';

            if (data.code === 1000) {
                renderAnimeInfo(data, forceApi);
                renderResults(data.results);
            } else {
                showError(data.message || '检索失败');
            }
        } catch (err) {
            loading.style.display = 'none';
            previewArea.style.display = 'block';
            showError('网络错误，请检查连接后重试');
        }
    }

    // --- 开始检索 ---
    searchBtn.addEventListener('click', () => doSearch(false));

    // --- 渲染作品信息 ---
    function renderAnimeInfo(data, forceApi) {
        const infoDiv = document.getElementById('animeInfo') || (() => {
            const div = document.createElement('div');
            div.id = 'animeInfo';
            div.className = 'anime-info';
            resultSection.insertBefore(div, resultSection.querySelector('h2'));
            return div;
        })();

        if (data.anime_name) {
            let sourceLabel = '';
            let cardClass = 'anime-card';
            if (data.source === 'local') { sourceLabel = '📚 本地标注'; }
            else if (data.source === 'api') { sourceLabel = '☁️ API 识别'; }
            else if (data.source === 'low_confidence') {
                sourceLabel = '⚠️ API 低可信度';
                cardClass = 'anime-card card-low';
            }
            let infoHtml = `
                <div class="${cardClass}">
                    <h3>🎬 ${data.anime_name}</h3>
                    <p class="anime-meta">
                        ${sourceLabel} ·
                        匹配度: ${(data.similarity * 100).toFixed(1)}%
                        ${data.episode ? `· 第 ${data.episode} 集` : ''}
                        ${data.timestamp_sec ? `· ${Math.floor(data.timestamp_sec / 60)}:${Math.floor(data.timestamp_sec % 60).toString().padStart(2, '0')}` : ''}
                    </p>
                    ${data.name_jp ? `<p class="anime-meta">日文名: ${data.name_jp}</p>` : ''}
                    ${data.name_en ? `<p class="anime-meta">英文名: ${data.name_en}</p>` : ''}
                </div>
            `;
            infoDiv.innerHTML = infoHtml;
            infoDiv.style.display = 'block';
        } else {
            infoDiv.innerHTML = '<div class="anime-card"><h3>未识别</h3><p>未在本地库或 API 中找到匹配的动漫信息</p></div>';
            infoDiv.style.display = 'block';
        }
        // 添加重新检索按钮
        let retryBtn = document.getElementById('retryBtn');
        if (!retryBtn) {
            retryBtn = document.createElement('button');
            retryBtn.id = 'retryBtn';
            retryBtn.className = 'btn btn-retry';
            retryBtn.textContent = '🔄 重新检索（调 API）';
            retryBtn.addEventListener('click', () => doSearch(true));
            infoDiv.appendChild(retryBtn);
        }
    }

    // --- 渲染结果 ---
    function renderResults(results) {
        if (!results || results.length === 0) {
            resultCount.textContent = '（无匹配结果）';
            resultGrid.innerHTML = '';
            resultSection.style.display = 'block';
            return;
        }

        resultCount.textContent = `（共 ${results.length} 个匹配）`;
        resultGrid.innerHTML = results.map(item => {
            const score = (item.similarity * 100).toFixed(1);
            return `
                <div class="result-card">
                    <img src="/image_library/${encodeURIComponent(item.path)}"
                         alt="${item.path}"
                         onerror="this.src='data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 width=%22200%22 height=%22200%22><rect fill=%22%23f0f0f0%22 width=%22200%22 height=%22200%22/><text fill=%22%23999%22 x=%2250%%22 y=%2250%%22 text-anchor=%22middle%22 dy=%22.3em%22>无预览</text></svg>'">
                    <div class="card-body">
                        <div class="card-score">${score}%</div>
                        <div class="card-path">${item.path}</div>
                    </div>
                </div>
            `;
        }).join('');
        resultSection.style.display = 'block';
    }

    // --- 错误提示 ---
    function showError(msg) {
        errorMsg.textContent = msg;
        errorMsg.style.display = 'block';
    }
    function hideError() {
        errorMsg.style.display = 'none';
    }
})();
