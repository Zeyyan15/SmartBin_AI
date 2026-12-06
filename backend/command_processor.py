
import re
import numpy as np
from sentence_transformers import SentenceTransformer


class CommandProcessor:

    def __init__(
        self,
        model_name="all-MiniLM-L6-v2",
        default_threshold=0.70,
        hardware_threshold=0.74,
        minimum_margin=0.06
    ):
        self.default_threshold = default_threshold
        self.hardware_threshold = hardware_threshold
        self.minimum_margin = minimum_margin

        self.commands = {
            "OPEN": [
                "open the dustbin",
                "open dustbin",
                "open the bin",
                "open bin",
                "please open the dustbin",
                "please open the bin",
                "open the lid",
                "can you open the bin",
                "can you open the dustbin",
                "unlock the dustbin",
                "open it for me"
            ],

            "CLOSE": [
                "close the dustbin",
                "close dustbin",
                "close the bin",
                "close bin",
                "please close the dustbin",
                "please close the bin",
                "close the lid",
                "shut the dustbin",
                "shut the lid",
                "please shut the bin",
                "please shut the dustbin",
                "close it for me"
            ],

            "STATUS": [
                "what is the bin status",
                "what is the dustbin status",
                "tell me the bin status",
                "tell me the dustbin status",
                "check the bin status",
                "check bin status",
                "is the bin full",
                "is the dustbin full",
                "what is the current status",
                "how is the dustbin doing",
                "is the bin available",
                "tell me if the bin is full",
                "what is the condition of the bin",

                # Common speech recognition variations
                "what is the pen status",
                "tell me the pen status",
                "check the pen status",
                "what is the bin's status",
                "how full is the dustbin",
                "is my dustbin available"
            ],

            "IDENTIFY": [
                "identify the waste",
                "identify waste",
                "recognize the waste",
                "recognize waste",
                "detect the waste",
                "detect waste",
                "what type of waste is this",
                "what is this waste",
                "classify this waste",
                "tell me what this object is",
                "what am I holding",
                "recognize this item",
                "what type of garbage is this"
            ],

            "LAST_WASTE": [
                "what was the last detected waste",
                "what was the last waste",
                "tell me the last detected waste",
                "show me the last detected waste",
                "what did the bin detect last",
                "what was detected last",
                "what was the previous waste",
                "tell me what the bin detected previously"
            ]
        }

        self.responses = {
            "OPEN": "Opening the dustbin.",
            "CLOSE": "Closing the dustbin.",
            "STATUS": "Checking the dustbin status.",
            "IDENTIFY": "Identifying the waste.",
            "LAST_WASTE": "Checking the last detected waste."
        }

        print("\nLoading semantic command recognition model...")

        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

        # Prepare all reference embeddings once.
        self.reference_embeddings = {}
        self.normalized_phrases = {}

        for command, phrases in self.commands.items():

            normalized_phrases = [
                self.normalize_text(phrase)
                for phrase in phrases
            ]

            self.normalized_phrases[command] = normalized_phrases

            embeddings = self.model.encode(
                normalized_phrases,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            self.reference_embeddings[command] = embeddings

        print("Semantic command recognition model loaded.")

    def normalize_text(self, text):
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)

        return text

    def _calculate_similarity(
        self,
        query_embedding,
        reference_embeddings
    ):
        """
        Embeddings are normalized, so dot product
        calculates cosine similarity.
        """

        return np.dot(
            reference_embeddings,
            query_embedding
        )

    def process(self, text):

        normalized = self.normalize_text(text)

        if not normalized:
            return None

        # Encode every input, including exact phrase matches.
        query_embedding = self.model.encode(
            normalized,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        command_scores = {}
        matched_phrases = {}

        exact_match_command = None

        # Calculate the best phrase similarity for each command.
        for command, phrases in self.commands.items():

            similarities = self._calculate_similarity(
                query_embedding,
                self.reference_embeddings[command]
            )

            best_index = int(np.argmax(similarities))

            command_scores[command] = float(
                similarities[best_index]
            )

            matched_phrases[command] = phrases[best_index]

            # Check whether the transcript exactly matches
            # any normalized reference phrase.
            if normalized in self.normalized_phrases[command]:
                exact_match_command = command

        # Rank commands by their best similarity.
        ranked_commands = sorted(
            command_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        best_command, best_score = ranked_commands[0]
        second_score = ranked_commands[1][1]

        margin = best_score - second_score

        # Exact matches are identified separately.
        # They still use the actual embedding similarity.
        if exact_match_command is not None:

            best_command = exact_match_command
            best_score = command_scores[best_command]

            return self._result(
                command=best_command,
                normalized=normalized,
                similarity=best_score,
                matched_phrase=normalized,
                scores=command_scores,
                match_type="EXACT",
                threshold=None,
                margin=margin
            )

        threshold = (
            self.hardware_threshold
            if best_command in ("OPEN", "CLOSE")
            else self.default_threshold
        )

        print("\nSemantic command matching:")
        print("Transcript:", normalized)
        print("Best command:", best_command)
        print(f"Similarity: {best_score:.4f}")
        print(f"Second-best similarity: {second_score:.4f}")
        print(f"Similarity margin: {margin:.4f}")
        print(f"Required threshold: {threshold:.2f}")

        # Reject weak or ambiguous matches.
        if (
            best_score < threshold
            or margin < self.minimum_margin
        ):

            return {
                "command": "UNKNOWN",
                "response": "Sorry, I did not understand that command.",
                "recognized_text": normalized,
                "similarity": best_score,
                "matched_phrase": matched_phrases[best_command],
                "scores": command_scores,
                "match_type": "REJECTED",
                "threshold": threshold,
                "margin": margin
            }

        return self._result(
            command=best_command,
            normalized=normalized,
            similarity=best_score,
            matched_phrase=matched_phrases[best_command],
            scores=command_scores,
            match_type="SEMANTIC",
            threshold=threshold,
            margin=margin
        )

    def _result(
        self,
        command,
        normalized,
        similarity,
        matched_phrase,
        scores,
        match_type,
        threshold,
        margin
    ):
        return {
            "command": command,
            "response": self.responses[command],
            "recognized_text": normalized,
            "similarity": float(similarity),
            "matched_phrase": matched_phrase,
            "scores": scores,
            "match_type": match_type,
            "threshold": threshold,
            "margin": margin
        }
