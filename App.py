import cv2
import numpy as np
from tkinter import Tk, Label, Button, filedialog, Scale, HORIZONTAL, Frame, StringVar, OptionMenu
from tkinter.colorchooser import askcolor
from PIL import Image, ImageTk

class ImageConverterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Converter Application")
        self.root.geometry("1100x750")
        self.root.configure(bg="#FDE6E6")  # Light pink background

        self.input_image = None
        self.processed_image = None
        self.foreground_color = (255, 255, 255) # Default: white foreground
        self.background_color = (0, 0, 0)  # Default: black background

        # Frames
        self.top_frame = Frame(root, bg="#FFD1DC", pady=10, relief="raised", bd=2)
        self.top_frame.pack(fill="x", pady=5)

        self.image_frame = Frame(root, bg="#FDE6E6", pady=10)
        self.image_frame.pack(fill="both", expand=True, padx=20)

        self.bottom_frame = Frame(root, bg="#FDE6E6", pady=10)
        self.bottom_frame.pack(fill="x", pady=5)

        # Top Buttons and Controls
        Button(
            self.top_frame, 
            text="Open Image", 
            command=self.open_image, 
            bg="#FFB6C1", 
            fg="#000000", 
            width=15, 
            font=("Arial", 10, "bold")
        ).pack(side="left", padx=5)

        Button(
            self.top_frame, 
            text="Foreground Color", 
            command=self.choose_foreground_color, 
            bg="#FFB6C1", 
            fg="#000000", 
            width=15, 
            font=("Arial", 10, "bold")
        ).pack(side="left", padx=5)

        Button(
            self.top_frame, 
            text="Background Color", 
            command=self.choose_background_color, 
            bg="#FFB6C1", 
            fg="#000000", 
            width=15, 
            font=("Arial", 10, "bold")
        ).pack(side="left", padx=5)

        self.threshold_label = Label(self.top_frame, text="Threshold:", bg="#FFD1DC", font=("Arial", 12, "bold"))
        self.threshold_label.pack(side="left", padx=5)

        self.threshold_slider = Scale(
            self.top_frame, 
            from_=0, 
            to=255, 
            orient=HORIZONTAL, 
            command=self.update_threshold, 
            bg="#FFD1DC"
        )
        self.threshold_slider.set(128)  # Default value
        self.threshold_slider.pack(side="left", padx=5)

        # Dropdown for Thresholding Method
        self.threshold_method = StringVar()
        self.threshold_method.set("Global")  # Default method
        self.method_menu = OptionMenu(
            self.top_frame, 
            self.threshold_method, 
            "Global", 
            "Adaptive", 
            command=self.update_threshold
        )
        self.method_menu.config(bg="#FFB6C1", fg="#000000", font=("Arial", 10, "bold"))
        self.method_menu.pack(side="left", padx=5)

        # Image Display Area
        self.input_label = Label(self.image_frame, text="Input Image", bg="#FDE6E6", font=("Arial", 12, "bold"))
        self.input_label.grid(row=0, column=0, padx=20, pady=10)

        self.output_label = Label(self.image_frame, text="Processed Image", bg="#FDE6E6", font=("Arial", 12, "bold"))
        self.output_label.grid(row=0, column=1, padx=20, pady=10)

        self.input_canvas = Label(self.image_frame, bg="#FFFFFF", relief="flat")  # Removed outline
        self.input_canvas.grid(row=1, column=0, padx=20, pady=10)

        self.output_canvas = Label(self.image_frame, bg="#FFFFFF", relief="flat")  # Removed outline
        self.output_canvas.grid(row=1, column=1, padx=20, pady=10)

        # Save Button
        self.save_button = Button(
            self.bottom_frame,
            text="Save",
            command=self.save_image,
            bg="#FF7F7F",  # Light red color
            font=("Arial", 14, "bold"),  # Made the button slightly bigger
            fg="#FFFFFF",
            relief="groove",
            width=10  # Increased width
        )
        self.save_button.pack(pady=10)  # Moved slightly up

        # Footer
        Label(
            self.bottom_frame, 
            text="Developed by NIRU . SHUHD . WILLY", 
            bg="#FDE6E6", 
            font=("Arial", 10, "italic")
        ).pack()

    def open_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Image Files", "*.jpg;*.png;*.jpeg")]
        )
        if file_path:
            self.input_image = cv2.imread(file_path)
            self.show_image(self.input_image, self.input_canvas)
            self.update_threshold(self.threshold_slider.get())  # Process with current threshold

    def choose_foreground_color(self):
        color = askcolor(title="Choose Foreground Color")
        if color[0]:  # If a color was chosen
            self.foreground_color = tuple(map(int, color[0]))
            self.update_threshold(self.threshold_slider.get())

    def choose_background_color(self):
        color = askcolor(title="Choose Background Color")
        if color[0]:  # If a color was chosen
            self.background_color = tuple(map(int, color[0]))
            self.update_threshold(self.threshold_slider.get())

    def update_threshold(self, _):
     if self.input_image is not None:
        # Convert to grayscale
        gray_image = cv2.cvtColor(self.input_image, cv2.COLOR_BGR2GRAY)

        # Step 1: Apply Denoising Filter
        denoised_image = cv2.fastNlMeansDenoising(gray_image, None, 10, 7, 21)

        # Step 2: Apply median blur
        blurred_image = cv2.medianBlur(denoised_image, 3)

        # Step 3: Apply CLAHE for local contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_image = clahe.apply(blurred_image)

        # Step 4: Apply Gaussian blur
        smoothed_image = cv2.GaussianBlur(clahe_image, (3, 3), 0)

        # Morphological Dilation
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        dilated_image = cv2.dilate(smoothed_image, kernel, iterations=1)

        # Choose thresholding method
        if self.threshold_method.get() == "Global":
            _, binary_image = cv2.threshold(
                dilated_image,
                thresh=self.threshold_slider.get(),
                maxval=255,
                type=cv2.THRESH_BINARY
            )
        elif self.threshold_method.get() == "Adaptive":
            binary_image = cv2.adaptiveThreshold(
                dilated_image,
                maxValue=255,
                adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                thresholdType=cv2.THRESH_BINARY,
                blockSize=11,
                C=2
            )

        # Map binary to colors
        output_image = np.zeros_like(self.input_image, dtype=np.uint8)
        output_image[binary_image == 255] = self.foreground_color
        output_image[binary_image == 0] = self.background_color

        self.processed_image = output_image
        self.show_image(self.processed_image, self.output_canvas)


    def save_image(self):
        if self.processed_image is not None:
            file_path = filedialog.asksaveasfilename(
                defaultextension=".jpg",
                filetypes=[("JPEG files", "*.jpg"), ("PNG files", "*.png")]
            )
            if file_path:
                cv2.imwrite(file_path, self.processed_image)

    def show_image(self, image, canvas):
        height, width = image.shape[:2]
        aspect_ratio = width / height

        # Resize to fit display area while maintaining aspect ratio
        max_width, max_height = 400, 300
        if width > height:
            new_width = min(width, max_width)
            new_height = int(new_width / aspect_ratio)
        else:
            new_height = min(height, max_height)
            new_width = int(new_height * aspect_ratio)

        resized_image = cv2.resize(image, (new_width, new_height))
        rgb_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_image)
        img_tk = ImageTk.PhotoImage(img)
        canvas.configure(image=img_tk, width=new_width, height=new_height)
        canvas.image = img_tk

if __name__ == "__main__":
    root = Tk()
    app = ImageConverterApp(root)
    root.mainloop()
