document.addEventListener('DOMContentLoaded', () => {
    // --- UI Elements ---
    // Note: Ensure your HTML elements match these IDs
    const recordButton = document.getElementById('recordButton');
    const stopButton = document.getElementById('stopButton');
    const loading = document.getElementById('loading');
    const resultsDiv = document.getElementById('results');
    const segmentsDiv = document.getElementById('segments');
    const errorDiv = document.getElementById('error');

    // --- State Variables ---
    let mediaRecorder;
    let audioChunks = [];
    let stream; // Variable to hold the microphone stream

    // --- Helper Functions ---
    function showLoading(isLoading) {
        if (isLoading) {
            loading.classList.remove('hidden');
            resultsDiv.classList.add('hidden');
            errorDiv.classList.add('hidden');
        } else {
            loading.classList.add('hidden');
        }
    }

    function showError(message) {
        showLoading(false);
        errorDiv.classList.remove('hidden');
        // Update the content of the paragraph tag inside the error div
        errorDiv.querySelector('p').textContent = message;
        resultsDiv.classList.add('hidden');
    }

    function displayResults(data) {
        showLoading(false);
        resultsDiv.classList.remove('hidden');
        segmentsDiv.innerHTML = ''; // Clear previous results

        if (!data || data.length === 0 || (data.length === 1 && data[0].speaker === "Error")) {
             // Handle no speech found or a backend error message
             const errorMessage = data && data.length === 1 && data[0].text ? data[0].text : 'No recognizable speech found or a server error occurred.';
             showError(errorMessage);
             return;
        } 
        
        data.forEach(segment => {
            const p = document.createElement('p');
            p.classList.add('segment');
            
            // 🔑 Robust CSS Class Generation: 
            // Ensures the speaker label (e.g., "shwetha") is safe for CSS (lowercase, hyphens instead of special chars).
            let speakerName = segment.speaker.toLowerCase();
            let safeSpeakerClass = speakerName.replace(/[^a-z0-9_-]/g, '-');
            
            p.classList.add(`speaker-${safeSpeakerClass}`); 
            
            p.innerHTML = `<strong>${segment.speaker}:</strong> ${segment.text}`;
            segmentsDiv.appendChild(p);
        });
    }

    // --- Recording Logic ---
    recordButton.addEventListener('click', async () => {
        audioChunks = [];
        showLoading(false);
        errorDiv.classList.add('hidden');
        resultsDiv.classList.add('hidden');

        try {
            // Request microphone access
            stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            
            // Use 'audio/webm' as it is widely supported and works well with Python backends
            mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
            
            mediaRecorder.ondataavailable = event => {
                audioChunks.push(event.data);
            };

            mediaRecorder.onstop = async () => {
                // Stop the microphone stream tracks immediately after recording stops
                if (stream) { stream.getTracks().forEach(track => track.stop()); }

                showLoading(true);
                const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                
                const formData = new FormData();
                formData.append('audio', audioBlob, 'conversation.webm'); // Use a consistent filename

                try {
                    const response = await fetch('/conversation', {
                        method: 'POST',
                        body: formData,
                    });

                    const data = await response.json();

                    if (response.ok) {
                        displayResults(data);
                    } else {
                        // Handle backend errors (e.g., 500 status from the server)
                        throw new Error(data.error || 'Failed to process conversation.');
                    }
                } catch (error) {
                    showError("Conversation Analysis Failed: " + error.message);
                } finally {
                    // Re-enable the record button after processing finishes
                    recordButton.disabled = false;
                }
            };
            
            // Start recording state
            mediaRecorder.start();
            recordButton.disabled = true;
            stopButton.disabled = false;
            recordButton.textContent = 'Recording...';
        } catch (err) {
            showError("Failed to access microphone. Please check your browser permissions.");
            recordButton.disabled = false;
        }
    });

    stopButton.addEventListener('click', () => {
        if (mediaRecorder && mediaRecorder.state === "recording") {
            mediaRecorder.stop();
            stopButton.disabled = true;
            recordButton.textContent = 'Processing...'; 
        }
    });
});