from ingestion import extract_frames
from embedding import get_image_embedding, get_text_embedding
from indexer import build_index, search_index


frames = extract_frames("video.mp4")


index, timestamps = build_index(frames)


query = input("Enter query: ")
results = search_index(query, index, timestamps)

print(results)