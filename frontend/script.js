document.addEventListener('DOMContentLoaded', () => {
    const imageInput = document.getElementById('image-input');
    const previewImg = document.getElementById('preview');
    const uploadPlaceholder = document.getElementById('upload-placeholder');
    const analyzeBtn = document.getElementById('analyze-btn');
    
    const loadingDiv = document.getElementById('loading');
    const resultsDiv = document.getElementById('results');

    let selectedFile = null;

    // Handle Image Selection
    imageInput.addEventListener('change', (event) => {
        const file = event.target.files[0];
        if (file) {
            selectedFile = file;
            const reader = new FileReader();
            
            reader.onload = function(e) {
                previewImg.src = e.target.result;
                previewImg.style.display = 'block';
                uploadPlaceholder.style.display = 'none';
                analyzeBtn.disabled = false;
            }
            
            reader.readAsDataURL(file);
            resultsDiv.classList.add('hidden'); 
        }
    });

    // Handle Communication with FastAPI Server
    analyzeBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        // Enter loading state
        analyzeBtn.disabled = true;
        loadingDiv.classList.remove('hidden');
        resultsDiv.classList.add('hidden');

        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            // Send the network packet to the Python backend
            const response = await fetch('http://localhost:8000/analyze', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                throw new Error(`System Error: ${response.status}`);
            }

            const data = await response.json();

            // Inject the calculated AI intelligence into the DOM
            document.getElementById('res-class').innerText = data.classification;
            
            // Adjust color based on prediction severity
            const classElement = document.getElementById('res-class');
            if(data.classification === "CRACK DETECTED") {
                classElement.style.color = "var(--accent-red)";
                classElement.style.textShadow = "0 0 8px rgba(239, 68, 68, 0.6)";
            } else {
                classElement.style.color = "var(--accent-amber)";
                classElement.style.textShadow = "0 0 8px rgba(245, 158, 11, 0.6)";
            }

            document.getElementById('res-conf').innerText = data.confidence;
            document.getElementById('res-caption').innerText = data.caption;
            document.getElementById('res-summary').innerText = data.summary;

            // Display results
            loadingDiv.classList.add('hidden');
            resultsDiv.classList.remove('hidden');
            analyzeBtn.disabled = false;

        } catch (error) {
            console.error('Telecommunications failure:', error);
            alert('CRITICAL ERROR: Failed to establish handshake with the AI Engine. Verify localhost:8000 is active.');
            
            loadingDiv.classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    });
});