class Solution:
    def decodeCiphertext(self, encodedText, rows):
        cols = len(encodedText) // rows
        return "".join(
            encodedText[j : j + min(rows, cols - j) * (cols + 1) : cols + 1]
            for j in range(cols)
        ).rstrip(" ")
