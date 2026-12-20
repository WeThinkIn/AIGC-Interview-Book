class Solution:
    def checkIfPangram(self, sentence):
        return len(set(sentence)) == 26
