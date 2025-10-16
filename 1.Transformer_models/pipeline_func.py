from transformers import pipeline


classifier = pipeline("sentiment-analysis")
print("--------- Sentiment Analysis ---------")
print("Input: I love hating you, I hate loving you")
result = classifier(["I love hating you", "I hate loving you"])
print(f"Output: {result}")


generator = pipeline("text-generation")
print("--------- Text Generation ---------")
print("Input: I would like to admit that")
result = generator("I would like to admit that", max_length=20, truncation=True)
print(f"Output: {result}")


summarizer = pipeline("summarization")
print("--------- Summarization ---------")
print("Input: lots of text that needs to be summarized")
result = summarizer(
    """
    America has changed dramatically during recent years. Not only has the number of 
    graduates in traditional engineering disciplines such as mechanical, civil, 
    electrical, chemical, and aeronautical engineering declined, but in most of 
    the premier American universities engineering curricula now concentrate on 
    and encourage largely the study of engineering science. As a result, there 
    are declining offerings in engineering subjects dealing with infrastructure, 
    the environment, and related issues, and greater concentration on high 
    technology subjects, largely supporting increasingly complex scientific 
    developments. While the latter is important, it should not be at the expense 
    of more traditional engineering.

    Rapidly developing economies such as China and India, as well as other 
    industrial countries in Europe and Asia, continue to encourage and advance 
    the teaching of engineering. Both China and India, respectively, graduate 
    six and eight times as many traditional engineers as does the United States. 
    Other industrial countries at minimum maintain their output, while America 
    suffers an increasingly serious decline in the number of engineering graduates 
    and a lack of well-educated engineers.
    """
)
print(f"Output: {result}")


classifier = pipeline("zero-shot-classification")
print("--------- Zero Shot Classification ---------")
print("Input: This is a course about the Transformers library")
result = classifier("This is a course about the Transformers library",
                    candidate_labels=["education", "politics", "business"])
print(f"Output: {result}")


mask_filler = pipeline("fill-mask")
print("--------- Mask Filling ---------")
print("Input: I have a <mask> named Lucas. He loves to play with his <mask>.")
result = mask_filler("I have a <mask> named Lucas. He loves to play with his <mask>.")
print(f"Output: {result}")


ner = pipeline("ner", grouped_entities=True)
print("--------- Named Entity Recognition ---------")
print("Input: I am Kyrylo and I live in Kyiv, Ukraine. I study at the University of Kyiv.")
result = ner("I am Kyrylo and I live in Kyiv, Ukraine. I study at the University of Kyiv.")
print(f"Output: {result}")


answerer = pipeline("question-answering")
print("--------- Question Answering ---------")
print("Input: How old is the oldest turtle?")
result = answerer(question="How old is the oldest turtle?",
                  context="The oldest turtle was 255 years old.")
print(f"Output: {result}")


translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-fr")
print("--------- Translation ---------")
print("Input: I love riding horses")
result = translator("I love riding horses")
print(f"Output: {result}")


image_classifier = pipeline("image-classification", model="google/vit-base-patch16-224")
print("--------- Image Classification ---------")
print("Input: image")
result = image_classifier("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg")
print(f"Output: {result}")


speech_recognizer = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3")
print("--------- Speech Recognition ---------")
print("Input: audio file")
result = speech_recognizer("https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac")
print(f"Output: {result}")

# and more
