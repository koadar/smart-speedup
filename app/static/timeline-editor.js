/**
 * Advanced Timeline Editor for Smart Speedup
 * Interactive timeline with segment editing, waveform display, and real-time preview
 */

class TimelineEditor {
    constructor() {
        this.canvas = document.getElementById('timeline-canvas');
        this.ctx = this.canvas.getContext('2d');
        this.waveform = null;
        this.playhead = document.getElementById('playhead');
        this.tooltip = document.getElementById('timeline-tooltip');
        
        // Video elements
        this.originalVideo = document.getElementById('original-video');
        this.previewVideo = document.getElementById('preview-video');
        
        // State
        this.segments = segments || [];
        this.selectedSegment = null;
        this.isDragging = false;
        this.dragStart = null;
        this.zoom = 1;
        this.timelineWidth = 0;
        this.timelineHeight = 128;
        this.totalDuration = 0;
        this.currentTime = 0;
        this.isPlaying = false;
        
        // Colors
        this.colors = {
            normal: '#22c55e',      // Green
            moderate: '#eab308',     // Yellow
            fast: '#ef4444',        // Red
            mlPredicted: '#8b5cf6', // Purple
            selected: '#3b82f6',    // Blue
            background: '#374151',   // Gray-700
            text: '#f3f4f6'         // Gray-100
        };
        
        this.init();
    }
    
    init() {
        this.setupCanvas();
        this.setupWaveform();
        this.setupEventListeners();
        this.loadTimelineData();
        this.renderTimeline();
        this.updateSegmentsList();
        this.updateAnalysisCharts();
        this.generateAIInsights();
    }
    
    setupCanvas() {
        // Set canvas size
        const rect = this.canvas.getBoundingClientRect();
        this.canvas.width = rect.width * window.devicePixelRatio;
        this.canvas.height = this.timelineHeight * window.devicePixelRatio;
        this.canvas.style.width = rect.width + 'px';
        this.canvas.style.height = this.timelineHeight + 'px';
        this.ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
        
        this.timelineWidth = rect.width;
    }
    
    setupWaveform() {
        // Initialize WaveSurfer for audio waveform
        this.waveform = WaveSurfer.create({
            container: '#waveform',
            waveColor: '#4a5568',
            progressColor: '#3b82f6',
            cursorColor: '#ef4444',
            barWidth: 2,
            barRadius: 3,
            responsive: true,
            height: 80,
            normalize: true
        });
        
        // Load audio from original video
        if (this.originalVideo.src) {
            this.waveform.load(this.originalVideo.src);
        }
    }
    
    setupEventListeners() {
        // Canvas events
        this.canvas.addEventListener('mousedown', this.onMouseDown.bind(this));
        this.canvas.addEventListener('mousemove', this.onMouseMove.bind(this));
        this.canvas.addEventListener('mouseup', this.onMouseUp.bind(this));
        this.canvas.addEventListener('contextmenu', this.onContextMenu.bind(this));
        
        // Video events
        this.originalVideo.addEventListener('loadedmetadata', this.onVideoLoaded.bind(this));
        this.originalVideo.addEventListener('timeupdate', this.onTimeUpdate.bind(this));
        
        // Control events
        document.getElementById('play-pause-btn').addEventListener('click', this.togglePlayback.bind(this));
        document.getElementById('timeline-zoom').addEventListener('input', this.onZoomChange.bind(this));
        document.getElementById('export-btn').addEventListener('click', this.exportVideo.bind(this));
        document.getElementById('save-project-btn').addEventListener('click', this.saveProject.bind(this));
        
        // Context menu events
        document.querySelectorAll('.context-menu-item').forEach(item => {
            item.addEventListener('click', this.onContextMenuAction.bind(this));
        });
        
        // Hide context menu on click outside
        document.addEventListener('click', () => {
            document.getElementById('context-menu').classList.add('hidden');
        });
        
        // Window resize
        window.addEventListener('resize', this.onResize.bind(this));
    }
    
    loadTimelineData() {
        if (timelineData) {
            this.totalDuration = timelineData.duration || 0;
            this.segments = timelineData.segments || this.segments;
        }
        
        // Update video duration displays
        this.updateDurationDisplays();
    }
    
    onVideoLoaded() {
        this.totalDuration = this.originalVideo.duration;
        this.updateDurationDisplays();
        this.renderTimeline();
    }
    
    onTimeUpdate() {
        this.currentTime = this.originalVideo.currentTime;
        this.updatePlayhead();
        this.updateTimeDisplays();
    }
    
    updatePlayhead() {
        const progress = this.currentTime / this.totalDuration;
        const x = progress * this.timelineWidth;
        this.playhead.style.left = x + 'px';
    }
    
    updateTimeDisplays() {
        document.getElementById('original-time').textContent = this.formatTime(this.currentTime);
        
        // Update preview time based on speed mapping
        const previewTime = this.calculatePreviewTime(this.currentTime);
        document.getElementById('preview-time').textContent = this.formatTime(previewTime);
    }
    
    updateDurationDisplays() {
        document.getElementById('original-duration').textContent = this.formatTime(this.totalDuration);
        
        const previewDuration = this.calculatePreviewDuration();
        document.getElementById('preview-duration').textContent = this.formatTime(previewDuration);
        
        const timeSaved = this.totalDuration - previewDuration;
        document.getElementById('time-saved').textContent = this.formatTime(timeSaved);
        
        const compressionRatio = ((timeSaved / this.totalDuration) * 100).toFixed(1);
        document.getElementById('compression-ratio').textContent = compressionRatio;
    }
    
    calculatePreviewTime(originalTime) {
        let previewTime = 0;
        
        for (const segment of this.segments) {
            if (originalTime <= segment.start) {
                break;
            } else if (originalTime <= segment.end) {
                // Time is within this segment
                const segmentProgress = originalTime - segment.start;
                previewTime += segmentProgress / segment.speed;
                break;
            } else {
                // Time is past this segment
                const segmentDuration = segment.end - segment.start;
                previewTime += segmentDuration / segment.speed;
            }
        }
        
        return previewTime;
    }
    
    calculatePreviewDuration() {
        let totalPreviewDuration = 0;
        
        for (const segment of this.segments) {
            const segmentDuration = segment.end - segment.start;
            totalPreviewDuration += segmentDuration / segment.speed;
        }
        
        return totalPreviewDuration;
    }
    
    renderTimeline() {
        // Clear canvas
        this.ctx.clearRect(0, 0, this.timelineWidth, this.timelineHeight);
        
        // Draw background
        this.ctx.fillStyle = this.colors.background;
        this.ctx.fillRect(0, 0, this.timelineWidth, this.timelineHeight);
        
        // Draw time markers
        this.drawTimeMarkers();
        
        // Draw segments
        this.drawSegments();
        
        // Draw selection
        if (this.selectedSegment) {
            this.drawSelection();
        }
    }
    
    drawTimeMarkers() {
        const step = this.totalDuration / 10; // 10 markers
        
        this.ctx.strokeStyle = '#6b7280';
        this.ctx.lineWidth = 1;
        this.ctx.font = '10px Arial';
        this.ctx.fillStyle = this.colors.text;
        
        for (let i = 0; i <= 10; i++) {
            const time = i * step;
            const x = (time / this.totalDuration) * this.timelineWidth;
            
            // Draw tick
            this.ctx.beginPath();
            this.ctx.moveTo(x, this.timelineHeight - 20);
            this.ctx.lineTo(x, this.timelineHeight);
            this.ctx.stroke();
            
            // Draw time label
            const timeStr = this.formatTime(time);
            const textWidth = this.ctx.measureText(timeStr).width;
            this.ctx.fillText(timeStr, x - textWidth / 2, this.timelineHeight - 25);
        }
    }
    
    drawSegments() {
        for (let i = 0; i < this.segments.length; i++) {
            const segment = this.segments[i];
            this.drawSegment(segment, i);
        }
    }
    
    drawSegment(segment, index) {
        const startX = (segment.start / this.totalDuration) * this.timelineWidth;
        const endX = (segment.end / this.totalDuration) * this.timelineWidth;
        const width = endX - startX;
        const height = this.timelineHeight - 40;
        
        // Choose color based on speed
        let color;
        if (segment.speed === 1.0) {
            color = this.colors.normal;
        } else if (segment.speed <= 2.0) {
            color = this.colors.moderate;
        } else {
            color = this.colors.fast;
        }
        
        // Add ML prediction indicator
        if (segment.reason && segment.reason.includes('ml_')) {
            color = this.colors.mlPredicted;
        }
        
        // Draw segment rectangle
        this.ctx.fillStyle = color;
        this.ctx.fillRect(startX, 20, width, height);
        
        // Draw border
        this.ctx.strokeStyle = '#000';
        this.ctx.lineWidth = 1;
        this.ctx.strokeRect(startX, 20, width, height);
        
        // Draw speed label
        if (width > 30) {
            this.ctx.fillStyle = '#000';
            this.ctx.font = '12px Arial';
            this.ctx.textAlign = 'center';
            const speedText = segment.speed === 1.0 ? '1x' : segment.speed.toFixed(1) + 'x';
            this.ctx.fillText(speedText, startX + width / 2, 40);
        }
        
        // Draw segment index
        this.ctx.fillStyle = this.colors.text;
        this.ctx.font = '10px Arial';
        this.ctx.textAlign = 'left';
        this.ctx.fillText((index + 1).toString(), startX + 2, 15);
    }
    
    drawSelection() {
        if (!this.selectedSegment) return;
        
        const startX = (this.selectedSegment.start / this.totalDuration) * this.timelineWidth;
        const endX = (this.selectedSegment.end / this.totalDuration) * this.timelineWidth;
        const width = endX - startX;
        const height = this.timelineHeight - 40;
        
        // Draw selection border
        this.ctx.strokeStyle = this.colors.selected;
        this.ctx.lineWidth = 3;
        this.ctx.strokeRect(startX - 1, 19, width + 2, height + 2);
    }
    
    onMouseDown(event) {
        const rect = this.canvas.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;
        
        // Find clicked segment
        const clickedSegment = this.getSegmentAtPosition(x, y);
        
        if (clickedSegment) {
            this.selectedSegment = clickedSegment;
            this.updateSegmentEditor();
        } else {
            this.selectedSegment = null;
            this.updateSegmentEditor();
        }
        
        this.isDragging = true;
        this.dragStart = { x, y };
        
        this.renderTimeline();
    }
    
    onMouseMove(event) {
        const rect = this.canvas.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;
        
        // Update tooltip
        this.updateTooltip(x, y);
        
        if (this.isDragging && this.selectedSegment) {
            // Handle segment dragging/resizing
            this.handleSegmentDrag(x, y);
        }
    }
    
    onMouseUp(event) {
        this.isDragging = false;
        this.dragStart = null;
    }
    
    onContextMenu(event) {
        event.preventDefault();
        
        const rect = this.canvas.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;
        
        const segment = this.getSegmentAtPosition(x, y);
        
        if (segment) {
            this.selectedSegment = segment;
            this.showContextMenu(event.clientX, event.clientY);
        }
    }
    
    getSegmentAtPosition(x, y) {
        if (y < 20 || y > this.timelineHeight - 20) return null;
        
        const time = (x / this.timelineWidth) * this.totalDuration;
        
        return this.segments.find(segment => 
            time >= segment.start && time <= segment.end
        );
    }
    
    updateTooltip(x, y) {
        const time = (x / this.timelineWidth) * this.totalDuration;
        const segment = this.getSegmentAtPosition(x, y);
        
        document.getElementById('tooltip-time').textContent = this.formatTime(time);
        
        if (segment) {
            document.getElementById('tooltip-speed').textContent = `Speed: ${segment.speed}x`;
            document.getElementById('tooltip-reason').textContent = this.formatReason(segment.reason);
            
            this.tooltip.style.left = (x + 10) + 'px';
            this.tooltip.style.top = (y - 50) + 'px';
            this.tooltip.classList.remove('opacity-0');
        } else {
            this.tooltip.classList.add('opacity-0');
        }
    }
    
    showContextMenu(x, y) {
        const contextMenu = document.getElementById('context-menu');
        contextMenu.style.left = x + 'px';
        contextMenu.style.top = y + 'px';
        contextMenu.classList.remove('hidden');
    }
    
    onContextMenuAction(event) {
        const action = event.target.dataset.action;
        
        if (!this.selectedSegment) return;
        
        switch (action) {
            case 'split':
                this.splitSegment();
                break;
            case 'merge':
                this.mergeSegment();
                break;
            case 'delete':
                this.deleteSegment();
                break;
            case 'set-normal':
                this.setSegmentSpeed(1.0);
                break;
            case 'set-fast':
                this.setSegmentSpeed(2.0);
                break;
        }
        
        document.getElementById('context-menu').classList.add('hidden');
    }
    
    splitSegment() {
        if (!this.selectedSegment) return;
        
        const midTime = (this.selectedSegment.start + this.selectedSegment.end) / 2;
        const originalEnd = this.selectedSegment.end;
        
        // Modify first segment
        this.selectedSegment.end = midTime;
        
        // Create second segment
        const newSegment = {
            ...this.selectedSegment,
            start: midTime,
            end: originalEnd
        };
        
        // Insert after current segment
        const index = this.segments.indexOf(this.selectedSegment);
        this.segments.splice(index + 1, 0, newSegment);
        
        this.renderTimeline();
        this.updateSegmentsList();
    }
    
    mergeSegment() {
        if (!this.selectedSegment) return;
        
        const index = this.segments.indexOf(this.selectedSegment);
        const nextSegment = this.segments[index + 1];
        
        if (nextSegment) {
            // Extend current segment to include next
            this.selectedSegment.end = nextSegment.end;
            
            // Remove next segment
            this.segments.splice(index + 1, 1);
            
            this.renderTimeline();
            this.updateSegmentsList();
        }
    }
    
    deleteSegment() {
        if (!this.selectedSegment) return;
        
        const index = this.segments.indexOf(this.selectedSegment);
        this.segments.splice(index, 1);
        
        this.selectedSegment = null;
        this.renderTimeline();
        this.updateSegmentsList();
        this.updateSegmentEditor();
    }
    
    setSegmentSpeed(speed) {
        if (!this.selectedSegment) return;
        
        this.selectedSegment.speed = speed;
        this.selectedSegment.reason = 'manual_override';
        
        this.renderTimeline();
        this.updateSegmentsList();
        this.updateSegmentEditor();
        this.updateDurationDisplays();
    }
    
    updateSegmentsList() {
        const container = document.getElementById('segments-list');
        container.innerHTML = '';
        
        this.segments.forEach((segment, index) => {
            const div = document.createElement('div');
            div.className = `p-3 bg-gray-700 rounded-lg cursor-pointer hover:bg-gray-600 transition-colors ${
                segment === this.selectedSegment ? 'ring-2 ring-blue-500' : ''
            }`;
            
            div.innerHTML = `
                <div class="flex justify-between items-center">
                    <div>
                        <div class="font-medium">Segment ${index + 1}</div>
                        <div class="text-sm text-gray-400">
                            ${this.formatTime(segment.start)} - ${this.formatTime(segment.end)}
                        </div>
                    </div>
                    <div class="text-right">
                        <div class="font-medium ${this.getSpeedColor(segment.speed)}">${segment.speed}x</div>
                        <div class="text-xs text-gray-400">${this.formatReason(segment.reason)}</div>
                    </div>
                </div>
            `;
            
            div.addEventListener('click', () => {
                this.selectedSegment = segment;
                this.updateSegmentsList();
                this.updateSegmentEditor();
                this.renderTimeline();
                
                // Seek to segment start
                this.originalVideo.currentTime = segment.start;
            });
            
            container.appendChild(div);
        });
    }
    
    updateSegmentEditor() {
        const editor = document.getElementById('segment-editor');
        
        if (!this.selectedSegment) {
            editor.innerHTML = `
                <div class="text-gray-400 text-center py-8">
                    Select a segment to edit its properties
                </div>
            `;
            return;
        }
        
        const segment = this.selectedSegment;
        
        editor.innerHTML = `
            <div class="space-y-4">
                <div>
                    <label class="block text-sm font-medium mb-2">Start Time</label>
                    <input type="number" id="segment-start" value="${segment.start.toFixed(2)}" 
                           step="0.1" min="0" max="${this.totalDuration}"
                           class="w-full bg-gray-700 rounded-lg px-3 py-2">
                </div>
                
                <div>
                    <label class="block text-sm font-medium mb-2">End Time</label>
                    <input type="number" id="segment-end" value="${segment.end.toFixed(2)}" 
                           step="0.1" min="0" max="${this.totalDuration}"
                           class="w-full bg-gray-700 rounded-lg px-3 py-2">
                </div>
                
                <div>
                    <label class="block text-sm font-medium mb-2">Speed Multiplier</label>
                    <input type="number" id="segment-speed" value="${segment.speed}" 
                           step="0.1" min="0.5" max="4.0"
                           class="w-full bg-gray-700 rounded-lg px-3 py-2">
                </div>
                
                <div>
                    <label class="block text-sm font-medium mb-2">Reason</label>
                    <select id="segment-reason" class="w-full bg-gray-700 rounded-lg px-3 py-2">
                        <option value="manual_override" ${segment.reason === 'manual_override' ? 'selected' : ''}>Manual Override</option>
                        <option value="high_silence" ${segment.reason === 'high_silence' ? 'selected' : ''}>High Silence</option>
                        <option value="high_repetition" ${segment.reason === 'high_repetition' ? 'selected' : ''}>High Repetition</option>
                        <option value="writing_detected" ${segment.reason === 'writing_detected' ? 'selected' : ''}>Writing Detected</option>
                        <option value="ml_prediction" ${segment.reason.includes('ml_') ? 'selected' : ''}>ML Prediction</option>
                    </select>
                </div>
                
                <div class="flex space-x-2">
                    <button id="apply-changes-btn" class="btn-primary flex-1">Apply Changes</button>
                    <button id="reset-segment-btn" class="btn-secondary">Reset</button>
                </div>
                
                <div class="mt-4 p-3 bg-gray-700 rounded-lg">
                    <h5 class="font-medium mb-2">Segment Analysis</h5>
                    <div class="text-sm text-gray-300 space-y-1">
                        <div>Duration: ${this.formatTime(segment.end - segment.start)}</div>
                        <div>Quality Score: ${(segment.quality_score || 0.5).toFixed(2)}</div>
                        <div>Confidence: ${(segment.confidence || 0.5).toFixed(2)}</div>
                    </div>
                </div>
            </div>
        `;
        
        // Add event listeners
        document.getElementById('apply-changes-btn').addEventListener('click', this.applySegmentChanges.bind(this));
        document.getElementById('reset-segment-btn').addEventListener('click', this.resetSegment.bind(this));
    }
    
    applySegmentChanges() {
        if (!this.selectedSegment) return;
        
        const startInput = document.getElementById('segment-start');
        const endInput = document.getElementById('segment-end');
        const speedInput = document.getElementById('segment-speed');
        const reasonInput = document.getElementById('segment-reason');
        
        this.selectedSegment.start = parseFloat(startInput.value);
        this.selectedSegment.end = parseFloat(endInput.value);
        this.selectedSegment.speed = parseFloat(speedInput.value);
        this.selectedSegment.reason = reasonInput.value;
        
        this.renderTimeline();
        this.updateSegmentsList();
        this.updateDurationDisplays();
    }
    
    updateAnalysisCharts() {
        // Placeholder for analysis charts
        // In a real implementation, these would show actual data visualization
        this.drawWritingChart();
        this.drawMotionChart();
        this.drawSpeechChart();
    }
    
    drawWritingChart() {
        const canvas = document.getElementById('writing-chart');
        const ctx = canvas.getContext('2d');
        
        // Simple placeholder chart
        ctx.fillStyle = '#3b82f6';
        ctx.fillRect(0, 0, canvas.width, canvas.height * 0.6);
        
        ctx.fillStyle = '#10b981';
        ctx.fillRect(canvas.width * 0.3, 0, canvas.width * 0.4, canvas.height * 0.8);
    }
    
    drawMotionChart() {
        const canvas = document.getElementById('motion-chart');
        const ctx = canvas.getContext('2d');
        
        // Simple motion visualization
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i < canvas.width; i += 5) {
            const y = canvas.height / 2 + Math.sin(i * 0.1) * 20;
            if (i === 0) ctx.moveTo(i, y);
            else ctx.lineTo(i, y);
        }
        ctx.stroke();
    }
    
    drawSpeechChart() {
        const canvas = document.getElementById('speech-chart');
        const ctx = canvas.getContext('2d');
        
        // Speech/silence visualization
        ctx.fillStyle = '#06b6d4';
        ctx.fillRect(0, 0, canvas.width * 0.7, canvas.height);
        
        ctx.fillStyle = '#64748b';
        ctx.fillRect(canvas.width * 0.7, 0, canvas.width * 0.3, canvas.height);
    }
    
    generateAIInsights() {
        const insights = document.getElementById('ai-insights');
        
        // Generate insights based on analysis
        const totalSegments = this.segments.length;
        const speedUpSegments = this.segments.filter(s => s.speed > 1.0).length;
        const avgSpeedUp = this.segments.reduce((sum, s) => sum + s.speed, 0) / totalSegments;
        
        insights.innerHTML = `
            <div class="space-y-2">
                <p>📊 Found ${totalSegments} segments, ${speedUpSegments} can be accelerated</p>
                <p>⚡ Average speed multiplier: ${avgSpeedUp.toFixed(1)}x</p>
                <p>🎯 High confidence segments: ${this.segments.filter(s => (s.confidence || 0) > 0.8).length}</p>
                <p>🤖 ML-powered decisions: ${this.segments.filter(s => s.reason && s.reason.includes('ml_')).length}</p>
            </div>
        `;
    }
    
    // Utility methods
    formatTime(seconds) {
        const minutes = Math.floor(seconds / 60);
        const secs = Math.floor(seconds % 60);
        return `${minutes.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
    }
    
    formatReason(reason) {
        const reasonMap = {
            'manual_override': 'Manual',
            'high_silence': 'Silent',
            'high_repetition': 'Repetitive',
            'writing_detected': 'Writing',
            'ml_prediction': 'AI Detected',
            'ml_high_silence': 'AI: Silent',
            'ml_high_repetition': 'AI: Repetitive'
        };
        
        return reasonMap[reason] || reason.replace(/_/g, ' ');
    }
    
    getSpeedColor(speed) {
        if (speed === 1.0) return 'text-green-400';
        if (speed <= 2.0) return 'text-yellow-400';
        return 'text-red-400';
    }
    
    togglePlayback() {
        const playBtn = document.getElementById('play-pause-btn');
        const playIcon = document.getElementById('play-icon');
        
        if (this.isPlaying) {
            this.originalVideo.pause();
            this.previewVideo.pause();
            playIcon.textContent = '▶️';
            this.isPlaying = false;
        } else {
            this.originalVideo.play();
            this.previewVideo.play();
            playIcon.textContent = '⏸️';
            this.isPlaying = true;
        }
    }
    
    onZoomChange(event) {
        this.zoom = parseFloat(event.target.value);
        this.renderTimeline();
    }
    
    onResize() {
        this.setupCanvas();
        this.renderTimeline();
    }
    
    exportVideo() {
        const modal = document.getElementById('export-modal');
        modal.classList.remove('hidden');
        modal.classList.add('flex');
        
        // Simulate export progress
        this.simulateExport();
    }
    
    simulateExport() {
        const progressBar = document.getElementById('export-progress');
        const statusText = document.getElementById('export-status');
        const etaText = document.getElementById('export-eta');
        
        let progress = 0;
        const interval = setInterval(() => {
            progress += Math.random() * 10;
            
            if (progress >= 100) {
                progress = 100;
                clearInterval(interval);
                statusText.textContent = 'Export completed!';
                etaText.textContent = 'Ready for download';
                
                setTimeout(() => {
                    document.getElementById('export-modal').classList.add('hidden');
                    document.getElementById('export-modal').classList.remove('flex');
                }, 2000);
            } else {
                statusText.textContent = `Processing segment ${Math.ceil(progress / 10)}/${this.segments.length}`;
                const eta = Math.ceil((100 - progress) / 5);
                etaText.textContent = `Estimated time: ${eta} seconds`;
            }
            
            progressBar.style.width = progress + '%';
        }, 200);
    }
    
    saveProject() {
        const projectData = {
            segments: this.segments,
            totalDuration: this.totalDuration,
            exportSettings: {
                quality: document.getElementById('output-quality').value,
                normalizeAudio: document.getElementById('normalize-audio').checked,
                crossfadeAudio: document.getElementById('crossfade-audio').checked,
                includeChapters: document.getElementById('include-chapters').checked,
                includeMetadata: document.getElementById('include-metadata').checked
            },
            timestamp: new Date().toISOString()
        };
        
        const blob = new Blob([JSON.stringify(projectData, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        
        const a = document.createElement('a');
        a.href = url;
        a.download = 'smart-speedup-project.json';
        a.click();
        
        URL.revokeObjectURL(url);
    }
}

// Initialize timeline editor when page loads
document.addEventListener('DOMContentLoaded', () => {
    new TimelineEditor();
});




