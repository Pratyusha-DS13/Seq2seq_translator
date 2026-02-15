# 🧠 English → Hindi Translator (Seq2Seq + Attention)

A simple yet powerful **Neural Machine Translation (NMT)** model built using **PyTorch**, capable of translating short English sentences into Hindi.
The model uses an **Encoder–Decoder architecture with Attention** mechanism (Seq2Seq) to learn translation patterns between English and Hindi.

---

## 🚀 Features

* Built with **PyTorch**
* Uses **GRU-based Encoder and Decoder**
* Implements **Bahdanau-style Attention**
* Supports **Teacher Forcing** during training
* Handles padding, unknown tokens, and variable sequence lengths
* Includes **interactive translation** function

---

## 🧩 Model Architecture

1. **Encoder**: GRU-based RNN that encodes English sentences into hidden states.
2. **Attention**: Learns which parts of the input are most relevant at each decoding step.
3. **Decoder**: GRU with attention context to generate Hindi translations token-by-token.

---

## 🗂️ Dataset

A small, manually created parallel dataset of **English–Hindi sentence pairs**, including:

* Greetings and basic phrases
* Common questions
* Personal information
* Requests and needs
* Location-related queries

This dataset is embedded in the notebook itself for simplicity.

---

## ⚙️ Configuration

| Parameter                 | Value |
| ------------------------- | ----- |
| Embedding Dimension       | 256   |
| Hidden Size               | 512   |
| Teacher Forcing (initial) | 0.9   |
| Learning Rate             | 0.001 |
| Epochs                    | 3000  |
| Max Input Length          | 25    |
| Max Output Length         | 30    |

---

## 🧠 Training

The model trains end-to-end using **CrossEntropyLoss** (ignoring padding tokens).
Weights are saved automatically whenever a lower loss is achieved.

```bash
python english_hindi_translator.py
```

Output (example):

```
Epoch 2500 | Loss: 0.3291 | TF: 0.45 | Best: 0.3014
Training completed! Best loss: 0.3014
Model saved as 'best_model.pth'
```

---

## 🧾 Usage

### 1️⃣ Translate predefined sentences

```python
translate("hello")
translate("where is the hotel")
translate("i need water and food")
```

### 2️⃣ Interactive Translation

```python
translate_interactive("my name is alex")
```

Example output:

```
EN: hello                     -> HI: नमस्ते
EN: good morning              -> HI: सुप्रभात
EN: what is your name         -> HI: आपका नाम क्या है
EN: i need help               -> HI: मुझे मदद चाहिए
```

---

## 🧠 Model Summary

* Encoder: 2-layer GRU
* Decoder: 2-layer GRU with attention
* Total parameters: ~11 million
* Optimizer: Adam
* Loss: CrossEntropy (ignore `<PAD>` tokens)

---

## 🧪 Example Results

| English Sentence      | Hindi Translation |
| --------------------- | ----------------- |
| hello                 | नमस्ते            |
| how are you           | आप कैसे हैं       |
| thank you very much   | बहुत बहुत धन्यवाद |
| where is the hospital | अस्पताल कहाँ है   |
| my name is john       | मेरा नाम जॉन है   |
| i need help           | मुझे मदद चाहिए    |

---

## 🧰 Files

```
📁 english-hindi-translator/
├── english_hindi_translator.ipynb   # Main training notebook
├── best_model.pth                   # Saved best model weights
├── README.md                        # Project documentation
```

---

## 🧩 Future Improvements

* Add **Transformer-based** architecture
* Expand dataset for general conversation
* Implement **BLEU score evaluation**
* Integrate **Speech-to-Text and Text-to-Speech** for live translation

---

## 📜 License

This project is open-source under the **MIT License**.

---

## 💡 Author

**Pratyusha Mukherjee**
*Data Science & AI Enthusiast*
📧 Feel free to reach out for collaboration!
