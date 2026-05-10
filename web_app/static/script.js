const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const loader = document.getElementById('loader');
const resultsSection = document.getElementById('results-section');

// Trigger file input on click
dropZone.addEventListener('click', () => fileInput.click());

// Drag & Drop handlers
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-active');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-active');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-active');
    const files = e.dataTransfer.files;
    if (files.length) handleUpload(files[0]);
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) handleUpload(e.target.files[0]);
});

async function handleUpload(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file.');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);

    // Show Loader
    loader.style.display = 'flex';
    resultsSection.style.display = 'none';

    try {
        const response = await fetch('/upscale', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) throw new Error('Failed to process image');

        const data = await response.json();
        displayResults(data);
    } catch (error) {
        console.error(error);
        alert('Error processing image. Check server console.');
    } finally {
        loader.style.display = 'none';
    }
}

function displayResults(data) {
    // Update individual cards
    document.getElementById('img-original').src = `data:image/png;base64,${data.original}`;
    document.getElementById('img-bicubic').src = `data:image/png;base64,${data.bicubic}`;
    document.getElementById('img-ours').src = `data:image/png;base64,${data.ours}`;

    // Update dimensions
    document.getElementById('info-original').textContent = `${data.width}x${data.height} px (shown zoomed)`;
    document.getElementById('info-bicubic').textContent = `${data.width*4}x${data.height*4} px (4.0x)`;
    document.getElementById('info-ours').textContent = `${data.width*4}x${data.height*4} px (4.0x)`;

    // Update comparison strip
    document.getElementById('comp-original').src = `data:image/png;base64,${data.original}`;
    document.getElementById('comp-bicubic').src = `data:image/png;base64,${data.bicubic}`;
    document.getElementById('comp-ours').src = `data:image/png;base64,${data.ours}`;

    // Show both sections
    resultsSection.style.display = 'flex';
    document.getElementById('comparison-section').style.display = 'block';
    
    // Smooth scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}
