import logging
import exifread

logger = logging.getLogger(__name__)

def check_exif_provenance(image_path: str) -> dict:
    """
    Checks the EXIF metadata of an image to see if it contains strong camera signatures.
    Returns:
    {
      "is_real": bool,       # True if strong camera metadata is found
      "confidence": float,   # Probability of being real [0.0 - 1.0]
      "info": str,           # Details about the camera
      "exif": dict           # Full parsed EXIF tags
    }
    """
    try:
        with open(image_path, 'rb') as f:
            tags = exifread.process_file(f, details=False)
            
        if not tags:
            return {"is_real": False, "confidence": 0.0, "info": "No EXIF data found.", "exif": {}}
            
        # Common keys that dictate a real camera image and are usually stripped by AI or editing
        camera_make = tags.get("Image Make")
        camera_model = tags.get("Image Model")
        software = tags.get("Image Software")
        date_time_orig = tags.get("EXIF DateTimeOriginal")
        
        # Convert tags for clean JSON output
        clean_tags = {k: str(v) for k, v in tags.items() if k not in ('JPEGThumbnail', 'TIFFThumbnail', 'Filename', 'EXIF MakerNote')}
        
        # If we have a Make and a Model, it's highly likely to be a raw camera output
        if camera_make and camera_model:
            # But wait, some AI tools inject "Make: AI" or "Software: Midjourney"
            # We must cross reference with AI signatures just in case.
            make_str = str(camera_make).lower()
            model_str = str(camera_model).lower()
            soft_str = str(software).lower() if software else ""
            
            ai_indicators = ['ai', 'midjourney', 'dall-e', 'stable diffusion', 'photoshop']
            
            for indicator in ai_indicators:
                if indicator in make_str or indicator in model_str or indicator in soft_str:
                    return {"is_real": False, "confidence": 0.0, "info": f"Found AI/Editing signature in EXIF: {indicator}", "exif": clean_tags}
            
            # Appears to be a genuine camera
            info_str = f"Camera: {camera_make} {camera_model}"
            if date_time_orig:
                info_str += f" | Date: {date_time_orig}"
                
            return {"is_real": True, "confidence": 0.85, "info": info_str, "exif": clean_tags}
            
        return {"is_real": False, "confidence": 0.2, "info": "Partial EXIF found, but no explicit structural camera data.", "exif": clean_tags}

    except Exception as e:
        logger.error(f"Error reading EXIF: {e}")
        return {"is_real": False, "confidence": 0.0, "info": "Failed to read EXIF.", "exif": {}}
