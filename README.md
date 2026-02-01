# TASK 2

## 1) Detail the steps taken to preprocess the text data.

1. **Dataset Loading**
  
   The folk-mythology-tales dataset has been loaded using the HuggingFace `datasets` library and split into 90% for training and 10% for validation sets.

2. **Tokenization**
    
    The text is tokenized using TorchText’s `basic_english` tokenizer, converting raw text into word-level tokens.

3. **Vocabulary Construction**
   
   A vocabulary is built from the training set, including only tokens with a minimum frequency of 3. Special tokens `<unk>` (unknown) and `<eos>` (end of sentence) are added.

4. **Numericalization**
   
   Tokens are convrted into numbers so the model can understand and process the text. Each word is replaced with a unique number taken from the vocabulary.

5. **Batch Preparation**
    
    All the word numbers are joined into one long sequence, then divided into equal-sized batches. Each batch is split so the model sees some words as input and learns to predict the next word.

---

## 2) Describe the model architecture and the training process.

1. **Architecture**

- Words are first turned into meaningful number vectors. 

- An LSTM reads the word sequence step by step and learns patterns in the text, with dropout to avoid overfitting.

- A final layer converts the LSTM output into a guess for the next word.

2. **Training Process**

- The model learns by comparing its predicted next word with the correct one and minimizing the error.

- It processes long text in smaller chunks to make sure training is done efficiently.

- Gradients are limited to keep training stable, and the learning rate is reduced when improvement slows.

- Performance is measured using perplexity, and the best-performing model has been saved.

---

# TASK 3

## 3) Provide documentation on how the web application interfaces with the language model.

1. **User Input**
   The user enters a text prompt on the web page and submits it using a form.

2. **Request Handling**
   The Flask backend receives the prompt through an HTTP POST request.

3. **Preprocessing**
   The input text is tokenized and converted into numbers using the same vocabulary that was created during model training.

4. **Model Inference**
   The trained LSTM model is loaded in memory.
   The prompt is fed into the model to initialize its hidden state, and the model then generates new words one by one.

5. **Text Generation**
   At each step the model predicts the next word based on previous words.
   Sampling techniques (temperature and top-k sampling) are used to make the output more natural.

6. **Postprocessing and Output**
   The generated wordS are converted back into text, cleaned to make sure it is understandable, and sent back to the web page to be displayed to the user.

---

## Sample Output from the Web Application

![web page screenshot](web-app-ss.png)
