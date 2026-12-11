"""
Project: Micro-Expression Detection via Motion Magnification
Technique: Eulerian Video Magnification
Language: Python with OpenCV, NumPy, SciPy
"""

import cv2
import numpy as np
import scipy.signal as signal
import time

class MotionMagnificationFromCamera:
    """
    Detects and amplifies tiny facial vibrations (micro-expressions)
    using Eulerian Video Magnification technique.
    No AI / No Machine Learning - Pure DSP
    """
    
    def __init__(self, amplification=15, freq_min=0.5, freq_max=3.0, duration_seconds=10):
        """
        Initialize the motion magnifier
        
        Parameters:
        - amplification: How much to amplify the motion (higher = stronger effect)
        - freq_min: Minimum frequency to amplify (Hz) - facial vibrations are 0.5-3 Hz
        - freq_max: Maximum frequency to amplify (Hz)
        - duration_seconds: Recording duration in seconds
        """
        self.amplification = amplification
        self.freq_min = freq_min
        self.freq_max = freq_max
        self.duration_seconds = duration_seconds
    
    def record_from_camera(self):
        """
        Record video directly from laptop camera
        Returns: (frames list, fps, frame dimensions)
        """
        print("Opening camera...")
        # Try Windows backends and the first few camera indexes
        for index in range(3):
            for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
                cap = cv2.VideoCapture(index, backend)
                if cap.isOpened() and cap.read()[0]:
                    break
                cap.release()
            if cap.isOpened():
                break
        
        if not cap.isOpened():
            print("Camera error! Please check privacy settings and allow camera access")
            return None, None, None
        
        # Get camera properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 30
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Camera ready - Resolution: {width}x{height} - FPS: {fps}")
        print(f"Recording for {self.duration_seconds} seconds...")
        print("Keep your head still and make small facial expressions")
        print("Starting in...")
        
        # Countdown
        for i in range(3, 0, -1):
            print(f"{i}...")
            time.sleep(1)
        print("RECORDING NOW!")
        
        frames = []
        start_time = time.time()
        
        while time.time() - start_time < self.duration_seconds:
            ret, frame = cap.read()
            if not ret:
                print("Camera stopped sending frames")
                break
            else:
                frames.append(frame.copy())  # clean copy, no overlay text
                # Add recording timer overlay
                elapsed = int(time.time() - start_time)
                remaining = self.duration_seconds - elapsed
                cv2.putText(frame, f"Recording: {elapsed}/{self.duration_seconds}s", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "Keep your head still", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                cv2.imshow('Recording - Press q to stop early', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Recording stopped early by user")
                    break
        
        # Real capture rate (camera's reported FPS is often inaccurate)
        if frames:
            fps = len(frames) / (time.time() - start_time)
        
        cap.release()
        cv2.destroyAllWindows()
        
        print(f"Recording complete - Captured {len(frames)} frames")
        return frames, fps, (height, width)
    
    def save_video(self, frames, fps, output_path):
        """Save frames as video file"""
        if frames is None or len(frames) == 0:
            print("No frames to save")
            return False
        
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        print(f"Video saved: {output_path}")
        return True
    
    def build_gaussian_pyramid(self, frame, levels=4):
        """Build Gaussian pyramid"""
        pyramid = [frame]
        current = frame.copy()
        
        for i in range(levels - 1):
            current = cv2.pyrDown(current)
            pyramid.append(current)
        
        return pyramid
    
    def build_laplacian_pyramid(self, gaussian_pyramid):
        """Build Laplacian pyramid from Gaussian pyramid"""
        pyramid = []
        for i in range(len(gaussian_pyramid) - 1):
            # Upsample the next level
            up = cv2.pyrUp(gaussian_pyramid[i + 1], 
                          dstsize=(gaussian_pyramid[i].shape[1], 
                                  gaussian_pyramid[i].shape[0]))
            # Laplacian = current - upsampled next
            laplacian = cv2.subtract(gaussian_pyramid[i], up)
            pyramid.append(laplacian)
        pyramid.append(gaussian_pyramid[-1])  # Last level is Gaussian
        return pyramid
    
    def reconstruct_from_laplacian_pyramid(self, laplacian_pyramid):
        """Reconstruct image from Laplacian pyramid"""
        current = laplacian_pyramid[-1]
        
        for i in range(len(laplacian_pyramid) - 2, -1, -1):
            current = cv2.pyrUp(current, 
                               dstsize=(laplacian_pyramid[i].shape[1],
                                       laplacian_pyramid[i].shape[0]))
            current = cv2.add(current, laplacian_pyramid[i])
        
        return current
    
    def temporal_bandpass_filter(self, data, fps):
        """Bandpass filter along the time axis (axis 0)"""
        nyquist = fps / 2
        low = self.freq_min / nyquist
        high = min(self.freq_max / nyquist, 0.99)
        if low >= high:
            raise ValueError(f"FPS too low ({fps:.1f}) for this frequency band")
        
        # 4th order Butterworth bandpass (SOS form is numerically stable)
        sos = signal.butter(4, [low, high], btype='band', output='sos')
        return signal.sosfiltfilt(sos, data, axis=0)
    
    def magnify_motion(self, frames, fps):
        """
        Main processing function - Amplifies tiny motions in video
        """
        if frames is None or len(frames) < 30:
            print("Not enough frames (minimum 30 required)")
            return None
        
        print(f"Processing {len(frames)} frames...")
        
        num_frames = len(frames)
        levels = 3  # Number of pyramid levels
        
        print("Building Laplacian pyramids...")
        all_pyramids = []
        for frame in frames:
            # Convert while still uint8 (U/V centered at 128), then to float
            yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV).astype(np.float32)
            gaussian_pyr = self.build_gaussian_pyramid(yuv, levels)
            all_pyramids.append(self.build_laplacian_pyramid(gaussian_pyr))
        
        print("Applying temporal filtering and amplification...")
        
        # Level 0 is skipped: it holds mostly camera noise
        for level in range(1, levels):
            print(f"  Processing level {level+1}/{levels}")
            level_data = np.stack([p[level] for p in all_pyramids])
            
            # Filter EVERY pixel along time, a few rows at a time to save memory
            for row in range(0, level_data.shape[1], 32):
                chunk = level_data[:, row:row+32]
                filtered = self.temporal_bandpass_filter(chunk, fps)
                filtered[..., 1:] *= 0.1  # less color amplification, fewer artifacts
                chunk += (self.amplification * filtered).astype(np.float32)
            
            for t in range(num_frames):
                all_pyramids[t][level] = level_data[t]
        
        print("Reconstructing amplified video...")
        magnified_frames = []
        
        for idx, pyramid in enumerate(all_pyramids):
            if idx % 50 == 0:
                print(f"  Reconstructing frame {idx}/{num_frames}")
            
            # Reconstruct from Laplacian pyramid
            reconstructed = self.reconstruct_from_laplacian_pyramid(pyramid)
            # Clip values to valid range
            reconstructed = np.clip(reconstructed, 0, 255)
            # Convert back to BGR
            reconstructed_bgr = cv2.cvtColor(reconstructed.astype(np.uint8), cv2.COLOR_YUV2BGR)
            magnified_frames.append(reconstructed_bgr)
        
        print("Motion magnification complete!")
        return magnified_frames
    
    def create_comparison_video(self, original_frames, magnified_frames, fps, output_path="comparison.mp4"):
        """Create side-by-side comparison video"""
        if magnified_frames is None or len(magnified_frames) == 0:
            print("No magnified video available for comparison")
            return
        
        min_frames = min(len(original_frames), len(magnified_frames))
        original_frames = original_frames[:min_frames]
        magnified_frames = magnified_frames[:min_frames]
        
        height, width = original_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width*2, height))
        
        for orig, mag in zip(original_frames, magnified_frames):
            orig, mag = orig.copy(), mag.copy()
            # Add labels
            cv2.putText(orig, "ORIGINAL VIDEO", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(mag, "MOTION MAGNIFIED", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(mag, f"Amplification: {self.amplification}x", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            # Draw red border around magnified video
            cv2.rectangle(mag, (0, 0), (width-1, height-1), (0, 0, 255), 3)
            
            # Combine side by side
            comparison = np.hstack((orig, mag))
            out.write(comparison)
        
        out.release()
        print(f"Comparison video saved: {output_path}")


# ====================== MAIN EXECUTION ======================

if __name__ == "__main__":
    print("="*60)
    print("MICRO-EXPRESSION DETECTION VIA MOTION MAGNIFICATION")
    print("Eulerian Video Magnification - Pure DSP (No AI/ML)")
    print("="*60)
    
    # Configuration
    RECORDING_DURATION = 8       # Seconds
    AMPLIFICATION_FACTOR = 15    # 10-30 (higher adds artifacts)
    
    # Create magnifier instance
    magnifier = MotionMagnificationFromCamera(
        amplification=AMPLIFICATION_FACTOR,
        freq_min=0.5,
        freq_max=3.0,
        duration_seconds=RECORDING_DURATION
    )
    
    # Step 1: Record from camera
    print("\nSTEP 1: Recording from Camera")
    print("="*40)
    frames, fps, _ = magnifier.record_from_camera()
    
    if frames is None or len(frames) < 30:
        print("\nRecording failed! Please check camera access")
    else:
        # Step 2: Save original video
        print("\nSTEP 2: Saving Original Video")
        print("="*40)
        magnifier.save_video(frames, fps, "original_recorded_face.mp4")
        
        # Step 3: Apply motion magnification
        print("\nSTEP 3: Applying Motion Magnification")
        print("="*40)
        print("This may take 1-2 minutes...")
        magnified_frames = magnifier.magnify_motion(frames, fps)
        
        if magnified_frames:
            # Step 4: Save results
            print("\nSTEP 4: Saving Results")
            print("="*40)
            magnifier.save_video(magnified_frames, fps, "magnified_face.mp4")
            magnifier.create_comparison_video(frames, magnified_frames, fps, "comparison_video.mp4")
            
            # Step 5: Summary
            print("\n" + "="*60)
            print("PROJECT COMPLETED SUCCESSFULLY!")
            print("="*60)
            print("\nOUTPUT FILES:")
            print("   1. original_recorded_face.mp4  - Original recording")
            print("   2. magnified_face.mp4          - Amplified vibrations")
            print("   3. comparison_video.mp4        - Side-by-side comparison")
            print(f"\nAMPLIFICATION FACTOR: {AMPLIFICATION_FACTOR}x")
            print(f"TOTAL FRAMES PROCESSED: {len(frames)}")
            print("\nWatch 'comparison_video.mp4' to see the difference!")
            print("="*60)
        else:
            print("\nProcessing failed! Try reducing amplification factor")