import pytesseract
import cv2
import json
import os
import re
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from PIL import Image, ImageEnhance
import numpy as np
import argparse


class ImprovedSignalMessageExtractor:
    def __init__(self, output_dir: str = "poc_output"):
        self.output_dir = output_dir
        self.data_file = os.path.join(output_dir, "extracted_data.json")
        self.debug_dir = os.path.join(output_dir, "debug")
        self.ensure_output_dirs()

    def ensure_output_dirs(self):
        """Create output directories if they don't exist"""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.debug_dir, exist_ok=True)

    def crop_message_area(self, image: np.ndarray) -> np.ndarray:
        """
        Crop the image to focus on the message area, removing UI elements
        """
        height, width = image.shape[:2]

        # For iPhone screenshots, typically:
        # - Top ~100-150px is status bar and header
        # - Bottom ~100px is keyboard/input area
        # Adjust these values based on your device/screenshots

        top_crop = int(height * 0.15)  # Remove top 15%
        bottom_crop = int(height * 0.12)  # Remove bottom 12%

        # Keep some side margins to avoid edge artifacts
        left_crop = int(width * 0.05)  # Remove left 5%
        right_crop = int(width * 0.05)  # Remove right 5%

        cropped = image[top_crop : height - bottom_crop, left_crop : width - right_crop]
        return cropped

    def preprocess_image_for_bubbles(
        self, image_path: str, save_debug: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Enhanced preprocessing specifically for Signal message bubbles
        """
        # Read image
        img = cv2.imread(image_path)
        original = img.copy()

        # Crop to message area
        img = self.crop_message_area(img)

        if save_debug:
            debug_path = os.path.join(
                self.debug_dir, f"01_cropped_{os.path.basename(image_path)}"
            )
            cv2.imwrite(debug_path, img)

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        # Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(blurred)

        if save_debug:
            debug_path = os.path.join(
                self.debug_dir, f"02_enhanced_{os.path.basename(image_path)}"
            )
            cv2.imwrite(debug_path, enhanced)

        return img, enhanced

    def detect_message_bubbles(
        self,
        processed_img: np.ndarray,
        original_img: np.ndarray,
        image_name: str,
        save_debug: bool = True,
    ) -> List[Tuple[int, int, int, int, str]]:
        """
        Detect individual message bubbles using color and contour detection
        Returns list of (x, y, w, h, bubble_type) tuples
        """
        bubbles = []

        # Convert original to HSV for better color detection
        hsv = cv2.cvtColor(original_img, cv2.COLOR_BGR2HSV)

        # Define color ranges for Signal message bubbles
        # Blue bubbles (sent messages) - adjust these ranges based on Signal's exact colors
        blue_lower = np.array([100, 100, 100])
        blue_upper = np.array([130, 255, 255])

        # Gray/white bubbles (received messages or system messages)
        gray_lower = np.array([0, 0, 50])
        gray_upper = np.array([180, 50, 200])

        # Create masks for different bubble colors
        blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)
        gray_mask = cv2.inRange(hsv, gray_lower, gray_upper)

        if save_debug:
            cv2.imwrite(
                os.path.join(self.debug_dir, f"03_blue_mask_{image_name}"), blue_mask
            )
            cv2.imwrite(
                os.path.join(self.debug_dir, f"04_gray_mask_{image_name}"), gray_mask
            )

        # Process each mask
        for mask, bubble_type in [(blue_mask, "sent"), (gray_mask, "received")]:
            # Clean up the mask
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            # Find contours
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                # Filter contours by area and aspect ratio
                area = cv2.contourArea(contour)
                if area < 500:  # Too small to be a message bubble
                    continue

                x, y, w, h = cv2.boundingRect(contour)

                # Filter by dimensions (message bubbles have certain proportions)
                if w < 50 or h < 20:  # Too small
                    continue
                if w / h > 10 or h / w > 3:  # Wrong aspect ratio
                    continue

                bubbles.append((x, y, w, h, bubble_type))

        # Sort bubbles by y-coordinate (top to bottom)
        bubbles.sort(key=lambda b: b[1])

        if save_debug and bubbles:
            debug_img = original_img.copy()
            for i, (x, y, w, h, btype) in enumerate(bubbles):
                color = (255, 0, 0) if btype == "sent" else (0, 255, 0)
                cv2.rectangle(debug_img, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    debug_img,
                    f"{i}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                )
            cv2.imwrite(
                os.path.join(self.debug_dir, f"05_detected_bubbles_{image_name}"),
                debug_img,
            )

        return bubbles

    def preprocess_bubble_for_ocr(self, bubble_img: np.ndarray) -> Image.Image:
        """
        Advanced preprocessing for better OCR text recognition
        """
        # Convert to grayscale if not already
        if len(bubble_img.shape) == 3:
            gray = cv2.cvtColor(bubble_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = bubble_img.copy()

        # Apply bilateral filter to reduce noise while keeping edges sharp
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)

        # Apply threshold to get binary image
        # Use adaptive threshold for better results with varying lighting
        binary = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        # Morphological operations to clean up the text
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # Invert if background is darker than text (white text on dark background)
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)

        return Image.fromarray(binary)

    def extract_text_from_bubble(
        self, image: np.ndarray, x: int, y: int, w: int, h: int
    ) -> str:
        """
        Extract text from a single message bubble with enhanced preprocessing
        """
        # Add padding around the bubble
        padding = 20
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(image.shape[1] - x, w + 2 * padding)
        h = min(image.shape[0] - y, h + 2 * padding)

        # Crop bubble
        bubble_img = image[y : y + h, x : x + w]

        if bubble_img.size == 0:
            return ""

        # Scale up small images
        if h < 60 or w < 150:
            scale_factor = max(3.0, 150.0 / max(h, w))
            new_width = int(w * scale_factor)
            new_height = int(h * scale_factor)
            bubble_img = cv2.resize(
                bubble_img, (new_width, new_height), interpolation=cv2.INTER_CUBIC
            )

        # Use advanced preprocessing
        pil_img = self.preprocess_bubble_for_ocr(bubble_img)

        # Try multiple OCR configurations
        configs = [
            r"--oem 3 --psm 7",  # Single text line
            r"--oem 3 --psm 8",  # Single word
            r"--oem 3 --psm 6",  # Single uniform block
        ]

        best_text = ""
        best_confidence = 0

        for config in configs:
            try:
                # Get text with confidence scores
                data = pytesseract.image_to_data(
                    pil_img, config=config, output_type=pytesseract.Output.DICT
                )

                # Filter out low-confidence words
                words = []
                confidences = []

                for i in range(len(data["text"])):
                    word = data["text"][i].strip()
                    conf = int(data["conf"][i])

                    if word and conf > 30:  # Only keep words with >30% confidence
                        words.append(word)
                        confidences.append(conf)

                if words:
                    text = " ".join(words)
                    avg_confidence = sum(confidences) / len(confidences)

                    if avg_confidence > best_confidence:
                        best_text = text
                        best_confidence = avg_confidence

            except Exception as e:
                continue

        # Final text cleanup
        if best_text:
            # Normalize whitespace
            best_text = re.sub(r"\s+", " ", best_text).strip()

            # Remove obvious OCR artifacts
            best_text = re.sub(r"[|\\]", "", best_text)  # Remove common OCR noise

        return best_text

    def extract_timestamp_from_context(
        self, image: np.ndarray, bubble_y: int, bubble_h: int, image_name: str
    ) -> str:
        """
        Try to extract timestamp that might be near the message bubble
        """
        # Look for timestamps in the area around the bubble
        # Signal usually shows timestamps below message groups

        # Search area below the bubble
        search_y = bubble_y + bubble_h
        search_h = min(50, image.shape[0] - search_y)  # Look 50px below

        if search_h <= 0:
            return "Unknown"

        timestamp_area = image[search_y : search_y + search_h, :]
        pil_img = Image.fromarray(timestamp_area)

        # OCR config optimized for timestamps
        timestamp_config = r"--oem 3 --psm 8"

        try:
            text = pytesseract.image_to_string(pil_img, config=timestamp_config)

            # Look for time patterns
            time_patterns = [
                r"\b\d{1,2}:\d{2}\s*(?:AM|PM)\b",
                r"\b\d{1,2}:\d{2}\b",
                r"\b(?:Today|Yesterday|Now)\b",
                r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
            ]

            for pattern in time_patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    return match.group()

            return "Unknown"

        except:
            return "Unknown"

    def determine_sender(self, bubble_type: str, conversation_title: str) -> str:
        """
        Determine sender based on bubble type and conversation context
        """
        if "Note to Self" in conversation_title:
            return "Self"
        elif bubble_type == "sent":
            return "You"
        else:
            return "Unknown"  # Would need additional logic for group chats

    def parse_signal_messages(self, image_path: str) -> List[Dict]:
        """
        Main parsing function using bubble detection
        """
        messages = []
        image_name = os.path.basename(image_path)

        print(f"Processing {image_name}...")

        # Preprocess image
        original_img, processed_img = self.preprocess_image_for_bubbles(image_path)

        # Detect message bubbles
        bubbles = self.detect_message_bubbles(processed_img, original_img, image_name)

        print(f"  Detected {len(bubbles)} message bubbles")

        # Extract conversation title (from the full original image)
        full_img = cv2.imread(image_path)
        conversation_title = self.extract_conversation_title(full_img)

        # Process each bubble
        for i, (x, y, w, h, bubble_type) in enumerate(bubbles):
            # Extract text from bubble
            text = self.extract_text_from_bubble(processed_img, x, y, w, h)

            if not text or len(text.strip()) < 2:
                continue

            # Try to extract timestamp
            timestamp = self.extract_timestamp_from_context(
                processed_img, y, h, image_name
            )

            # Determine sender
            sender = self.determine_sender(bubble_type, conversation_title)

            # Create message record
            message = {
                "message_id": f"msg_{len(messages)+1:03d}",
                "screenshot_file": image_name,
                "sender": sender,
                "timestamp": timestamp,
                "message_content": text,
                "bubble_type": bubble_type,
                "bubble_position": {"x": x, "y": y, "width": w, "height": h},
                "confidence_score": self.calculate_confidence_score(text),
                "tags": self._generate_tags(text),
            }

            messages.append(message)
            print(f"    Message {i+1}: '{text[:50]}...' ({sender})")

        return messages

    def extract_conversation_title(self, image: np.ndarray) -> str:
        """
        Extract conversation title from the top of the screenshot
        """
        # Crop header area
        height = image.shape[0]
        header = image[: int(height * 0.2), :]  # Top 20%

        gray = cv2.cvtColor(header, cv2.COLOR_BGR2GRAY)
        pil_img = Image.fromarray(gray)

        try:
            text = pytesseract.image_to_string(pil_img, config=r"--oem 3 --psm 6")

            # Look for conversation names
            lines = text.strip().split("\n")
            for line in lines:
                line = line.strip()
                if len(line) > 3 and "Note to Self" in line:
                    return "Note to Self"
                elif len(line) > 3 and not any(char.isdigit() for char in line[:5]):
                    # Likely a contact name
                    return line

            return "Unknown Conversation"
        except:
            return "Unknown Conversation"

    def calculate_confidence_score(self, text: str) -> float:
        """
        Calculate confidence score based on text characteristics
        """
        if not text:
            return 0.0

        # Factors that increase confidence
        score = 0.5

        # Has normal sentence structure
        if any(char in text for char in ".!?"):
            score += 0.1

        # Has reasonable word count
        word_count = len(text.split())
        if 2 <= word_count <= 50:
            score += 0.2

        # Contains common words
        common_words = ["the", "is", "a", "to", "and", "of", "you", "I", "can", "will"]
        if any(word in text.lower() for word in common_words):
            score += 0.1

        # Not too many special characters
        special_chars = sum(1 for char in text if not char.isalnum() and char != " ")
        if special_chars / len(text) < 0.3:
            score += 0.1

        return min(1.0, score)

    def _generate_tags(self, message_content: str) -> List[str]:
        """
        Generate tags based on message content
        """
        tags = []
        content_lower = message_content.lower()

        # Enhanced keyword tagging
        tag_keywords = {
            "meeting": [
                "meeting",
                "meet",
                "appointment",
                "schedule",
                "conference",
                "call",
            ],
            "urgent": ["urgent", "asap", "emergency", "important", "critical", "rush"],
            "question": [
                "?",
                "how",
                "what",
                "when",
                "where",
                "why",
                "can you",
                "could you",
            ],
            "confirmation": [
                "yes",
                "confirmed",
                "ok",
                "sure",
                "agreed",
                "sounds good",
                "got it",
            ],
            "location": [
                "address",
                "location",
                "place",
                "office",
                "building",
                "street",
                "city",
            ],
            "time": [
                "time",
                "clock",
                "hour",
                "minute",
                "am",
                "pm",
                "today",
                "tomorrow",
                "monday",
                "tuesday",
                "wednesday",
                "thursday",
                "friday",
                "saturday",
                "sunday",
            ],
            "money": [
                "$",
                "dollar",
                "cost",
                "price",
                "payment",
                "money",
                "paid",
                "buy",
                "purchase",
            ],
            "work": [
                "project",
                "task",
                "deadline",
                "finish",
                "complete",
                "work",
                "job",
            ],
            "personal": ["dogs", "pets", "family", "home", "house"],
            "test": ["test", "testing", "example", "sample"],
            "encryption": ["encrypt", "secure", "security", "private", "confidential"],
        }

        for tag, keywords in tag_keywords.items():
            if any(keyword in content_lower for keyword in keywords):
                tags.append(tag)

        # Message length tags
        word_count = len(message_content.split())
        if word_count <= 3:
            tags.append("short")
        elif word_count >= 20:
            tags.append("long")

        return tags

    def process_screenshots(self, screenshot_dir: str) -> Dict:
        """
        Process all screenshots in a directory using improved bubble detection
        """
        all_data = {
            "conversations": [],
            "metadata": {
                "processed_at": datetime.now().isoformat(),
                "total_screenshots": 0,
                "total_messages": 0,
                "processing_method": "bubble_detection",
            },
        }

        # Get all image files
        image_extensions = [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]
        screenshot_files = [
            f
            for f in os.listdir(screenshot_dir)
            if any(f.lower().endswith(ext) for ext in image_extensions)
        ]

        print(f"Found {len(screenshot_files)} screenshot(s) to process...")

        for filename in screenshot_files:
            file_path = os.path.join(screenshot_dir, filename)

            try:
                # Parse using bubble detection
                messages = self.parse_signal_messages_v2(file_path)
                all_data["conversations"].extend(messages)

                print(f"  ✅ Extracted {len(messages)} message(s) from {filename}")

            except Exception as e:
                print(f"  ❌ Error processing {filename}: {str(e)}")

        # Update metadata
        all_data["metadata"]["total_screenshots"] = len(screenshot_files)
        all_data["metadata"]["total_messages"] = len(all_data["conversations"])

        return all_data

    def save_data(self, data: Dict):
        """
        Save extracted data to JSON file
        """
        with open(self.data_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"\n📁 Data saved to: {self.data_file}")
        print(f"🔍 Debug images saved to: {self.debug_dir}")

    # Add these improved methods to your ImprovedSignalMessageExtractor class


def preprocess_bubble_for_ocr_v2(self, bubble_img: np.ndarray) -> Image.Image:
    """
    Enhanced preprocessing with better space preservation
    """
    # Convert to grayscale if not already
    if len(bubble_img.shape) == 3:
        gray = cv2.cvtColor(bubble_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = bubble_img.copy()

    # Less aggressive filtering to preserve spaces
    # Use median filter instead of bilateral for better space preservation
    filtered = cv2.medianBlur(gray, 3)

    # Enhance contrast more gently
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
    enhanced = clahe.apply(filtered)

    # Use Otsu's thresholding which often works better for text
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Much gentler morphological operations to avoid destroying spaces
    kernel = np.ones((1, 1), np.uint8)  # Smaller kernel
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Invert if needed (darker background)
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)

    return Image.fromarray(binary)


def extract_text_from_bubble_v2(
    self, image: np.ndarray, x: int, y: int, w: int, h: int
) -> str:
    """
    Enhanced text extraction with multiple preprocessing approaches
    """
    # Add padding around the bubble
    padding = 15
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(image.shape[1] - x, w + 2 * padding)
    h = min(image.shape[0] - y, h + 2 * padding)

    # Crop bubble
    bubble_img = image[y : y + h, x : x + w]

    if bubble_img.size == 0:
        return ""

    # Scale up more aggressively for small text
    min_height = 80  # Increased from 60
    min_width = 200  # Increased from 150

    if h < min_height or w < min_width:
        scale_factor = max(
            4.0, min_height / h, min_width / w
        )  # More aggressive scaling
        new_width = int(w * scale_factor)
        new_height = int(h * scale_factor)
        bubble_img = cv2.resize(
            bubble_img, (new_width, new_height), interpolation=cv2.INTER_CUBIC
        )

    # Try multiple preprocessing approaches
    preprocessing_methods = [
        self.preprocess_bubble_for_ocr_v2,  # Our improved method
        self.preprocess_bubble_for_ocr,  # Original method
        self.minimal_preprocessing,  # New minimal method
    ]

    # Expanded OCR configurations optimized for different text scenarios
    configs = [
        r"--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{}|;:,.<>? ",
        r"--oem 3 --psm 8 -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{}|;:,.<>? ",
        r"--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{}|;:,.<>? ",
        r"--oem 3 --psm 13",  # Raw line, treat as single text line
        r"--oem 1 --psm 7",  # Try different OCR engine
        r"--oem 3 --psm 7",  # Default single line
    ]

    best_results = []

    # Try each preprocessing method with each config
    for preprocess_func in preprocessing_methods:
        try:
            pil_img = preprocess_func(bubble_img)

            for config in configs:
                try:
                    # Get detailed OCR data
                    data = pytesseract.image_to_data(
                        pil_img, config=config, output_type=pytesseract.Output.DICT
                    )

                    # Reconstruct text with proper spacing
                    words = []
                    confidences = []

                    for i in range(len(data["text"])):
                        word = data["text"][i].strip()
                        conf = int(data["conf"][i]) if data["conf"][i] != "-1" else 0

                        if word and conf > 20:  # Lower confidence threshold
                            words.append(word)
                            confidences.append(conf)

                    if words:
                        text = " ".join(words)  # Proper spacing reconstruction
                        avg_confidence = sum(confidences) / len(confidences)

                        # Also try simple string extraction as fallback
                        simple_text = pytesseract.image_to_string(
                            pil_img, config=config
                        ).strip()

                        # Use the result with better characteristics
                        if (
                            len(simple_text) > len(text)
                            and len(simple_text.split()) > 1
                        ):
                            best_results.append(
                                (
                                    simple_text,
                                    avg_confidence,
                                    preprocess_func.__name__,
                                    config,
                                )
                            )
                        else:
                            best_results.append(
                                (text, avg_confidence, preprocess_func.__name__, config)
                            )

                except Exception as e:
                    continue

        except Exception as e:
            continue

    # Select best result based on multiple criteria
    if best_results:
        # Sort by: 1) presence of spaces, 2) confidence, 3) reasonable length
        def score_result(result):
            text, conf, method, config = result
            score = conf

            # Bonus for having spaces (indicates word separation)
            if " " in text:
                score += 20

            # Bonus for reasonable word count
            word_count = len(text.split())
            if 2 <= word_count <= 50:
                score += 10

            # Penalty for very short or very long text
            if len(text) < 3:
                score -= 30
            elif len(text) > 200:
                score -= 10

            return score

        best_results.sort(key=score_result, reverse=True)
        best_text = best_results[0][0]

        # Final cleanup while preserving spaces
        best_text = self.clean_ocr_text(best_text)
        return best_text

    return ""


def minimal_preprocessing(self, bubble_img: np.ndarray) -> Image.Image:
    """
    Minimal preprocessing to preserve original text spacing
    """
    # Convert to grayscale if not already
    if len(bubble_img.shape) == 3:
        gray = cv2.cvtColor(bubble_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = bubble_img.copy()

    # Only apply gentle contrast enhancement
    enhanced = cv2.convertScaleAbs(gray, alpha=1.2, beta=10)

    return Image.fromarray(enhanced)


def clean_ocr_text(self, text: str) -> str:
    """
    Clean OCR text while preserving meaningful spaces
    """
    if not text:
        return ""

    # Remove excessive whitespace but preserve single spaces
    text = re.sub(r"\s+", " ", text)

    # Remove common OCR artifacts
    text = re.sub(r"[|\\`~]", "", text)  # Remove pipe, backslash, backtick, tilde

    # Fix common OCR character substitutions
    replacements = {
        "0": "O",  # Only replace if it makes sense contextually
        "1": "I",  # Only in certain contexts
        "5": "S",  # Only in certain contexts
    }

    # Apply context-aware replacements
    words = text.split()
    cleaned_words = []

    for word in words:
        # Skip replacement for obvious numbers
        if word.isdigit():
            cleaned_words.append(word)
            continue

        # Apply selective character replacements
        cleaned_word = word

        # Replace obvious OCR mistakes in word contexts
        if len(word) > 2:  # Only for longer words
            # Replace 0 with O if surrounded by letters
            cleaned_word = re.sub(r"(?<=[a-zA-Z])0(?=[a-zA-Z])", "O", cleaned_word)
            # Replace 1 with I in certain contexts
            cleaned_word = re.sub(r"(?<=[a-zA-Z])1(?=[a-zA-Z])", "I", cleaned_word)

        cleaned_words.append(cleaned_word)

    text = " ".join(cleaned_words)

    # Final cleanup
    text = text.strip()

    return text


# Also update the main parsing method to use the new extraction
def parse_signal_messages_v2(self, image_path: str) -> List[Dict]:
    """
    Main parsing function using improved OCR
    """
    messages = []
    image_name = os.path.basename(image_path)

    print(f"Processing {image_name} with improved OCR...")

    # Preprocess image
    original_img, processed_img = self.preprocess_image_for_bubbles(image_path)

    # Detect message bubbles
    bubbles = self.detect_message_bubbles(processed_img, original_img, image_name)

    print(f"  Detected {len(bubbles)} message bubbles")

    # Extract conversation title
    full_img = cv2.imread(image_path)
    conversation_title = self.extract_conversation_title(full_img)

    # Process each bubble with improved extraction
    for i, (x, y, w, h, bubble_type) in enumerate(bubbles):
        # Use improved text extraction
        text = self.extract_text_from_bubble_v2(processed_img, x, y, w, h)

        if not text or len(text.strip()) < 2:
            continue

        # Try to extract timestamp
        timestamp = self.extract_timestamp_from_context(processed_img, y, h, image_name)

        # Determine sender
        sender = self.determine_sender(bubble_type, conversation_title)

        # Create message record
        message = {
            "message_id": f"msg_{len(messages)+1:03d}",
            "screenshot_file": image_name,
            "sender": sender,
            "timestamp": timestamp,
            "message_content": text,
            "bubble_type": bubble_type,
            "bubble_position": {"x": x, "y": y, "width": w, "height": h},
            "confidence_score": self.calculate_confidence_score(text),
            "tags": self._generate_tags(text),
        }

        messages.append(message)
        print(f"    Message {i+1}: '{text[:50]}...' ({sender})")

    return messages


# Enhanced Search Engine (same as original but with bubble info)
class EnhancedSignalSearchEngine:
    def __init__(self, data_file: str):
        self.data_file = data_file
        self.data = self.load_data()

    def load_data(self) -> Dict:
        """Load data from JSON file"""
        try:
            with open(self.data_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Data file {self.data_file} not found!")
            return {"conversations": []}

    def search_messages(
        self,
        keyword: str = None,
        sender: str = None,
        tag: str = None,
        bubble_type: str = None,
        min_confidence: float = None,
        limit: int = 10,
    ) -> List[Dict]:
        """
        Enhanced search with bubble type and confidence filtering
        """
        results = []

        for msg in self.data.get("conversations", []):
            match = True

            # Keyword search in message content
            if (
                keyword
                and keyword.lower() not in msg.get("message_content", "").lower()
            ):
                match = False

            # Sender filter
            if sender and sender.lower() not in msg.get("sender", "").lower():
                match = False

            # Tag filter
            if tag and tag.lower() not in [t.lower() for t in msg.get("tags", [])]:
                match = False

            # Bubble type filter
            if bubble_type and bubble_type != msg.get("bubble_type"):
                match = False

            # Confidence filter
            if min_confidence and msg.get("confidence_score", 0) < min_confidence:
                match = False

            if match:
                results.append(msg)

            if len(results) >= limit:
                break

        return results

    def get_stats(self) -> Dict:
        """Get enhanced statistics about the data"""
        conversations = self.data.get("conversations", [])

        senders = set()
        all_tags = []
        bubble_types = {}
        confidence_scores = []

        for msg in conversations:
            senders.add(msg.get("sender", "Unknown"))
            all_tags.extend(msg.get("tags", []))

            bubble_type = msg.get("bubble_type", "unknown")
            bubble_types[bubble_type] = bubble_types.get(bubble_type, 0) + 1

            confidence_scores.append(msg.get("confidence_score", 0))

        tag_counts = {}
        for tag in all_tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

        avg_confidence = (
            sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        )

        return {
            "total_messages": len(conversations),
            "unique_senders": len(senders),
            "senders": list(senders),
            "bubble_types": bubble_types,
            "average_confidence": round(avg_confidence, 3),
            "most_common_tags": sorted(
                tag_counts.items(), key=lambda x: x[1], reverse=True
            )[:10],
        }


def main():
    parser = argparse.ArgumentParser(
        description="Improved Signal Screenshot OCR Extractor"
    )
    parser.add_argument("--extract", help="Directory containing screenshots to process")
    parser.add_argument("--search", help="Search keyword in extracted messages")
    parser.add_argument("--sender", help="Filter by sender name")
    parser.add_argument("--tag", help="Filter by tag")
    parser.add_argument(
        "--bubble-type",
        choices=["sent", "received"],
        help="Filter by message bubble type",
    )
    parser.add_argument(
        "--min-confidence", type=float, help="Minimum confidence score (0.0-1.0)"
    )
    parser.add_argument("--stats", action="store_true", help="Show statistics")
    parser.add_argument("--output", default="poc_output", help="Output directory")

    args = parser.parse_args()

    if args.extract:
        # Extract mode
        extractor = ImprovedSignalMessageExtractor(args.output)
        data = extractor.process_screenshots(args.extract)
        extractor.save_data(data)

        print(f"\n✅ Extraction complete!")
        print(f"📊 Processed {data['metadata']['total_screenshots']} screenshots")
        print(f"💬 Extracted {data['metadata']['total_messages']} messages")
        print(f"🔍 Check {extractor.debug_dir} for debug images")

    else:
        # Search mode
        data_file = os.path.join(args.output, "extracted_data.json")
        search_engine = EnhancedSignalSearchEngine(data_file)

        if args.stats:
            stats = search_engine.get_stats()
            print("📈 Statistics:")
            print(f"  Total messages: {stats['total_messages']}")
            print(f"  Unique senders: {stats['unique_senders']}")
            print(f"  Senders: {', '.join(stats['senders'])}")
            print(f"  Bubble types: {stats['bubble_types']}")
            print(f"  Average confidence: {stats['average_confidence']}")
            print(
                f"  Top tags: {', '.join([f'{tag} ({count})' for tag, count in stats['most_common_tags'][:5]])}"
            )

        else:
            # Search messages
            results = search_engine.search_messages(
                keyword=args.search,
                sender=args.sender,
                tag=args.tag,
                bubble_type=getattr(args, "bubble_type"),
                min_confidence=getattr(args, "min_confidence"),
            )

            print(f"🔍 Found {len(results)} matching message(s):")
            print("-" * 80)

            for msg in results:
                print(f"📱 {msg['screenshot_file']}")
                print(
                    f"👤 {msg['sender']} • 🕐 {msg['timestamp']} • 📍 {msg.get('bubble_type', 'unknown')} bubble"
                )
                print(f"💬 {msg['message_content']}")
                print(f"🎯 Confidence: {msg.get('confidence_score', 0):.2f}")
                if msg.get("tags"):
                    print(f"🏷️  {', '.join(msg['tags'])}")
                print("-" * 80)


if __name__ == "__main__":
    main()
