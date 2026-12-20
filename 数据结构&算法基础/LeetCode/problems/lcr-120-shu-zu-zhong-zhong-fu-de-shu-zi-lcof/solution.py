class Solution:
    def findRepeatDocument(self, documents):
        i = 0
        while i < len(documents):
            value = documents[i]
            if value == i:
                i += 1
            elif documents[value] == value:
                return value
            else:
                documents[i], documents[value] = documents[value], value
        return -1
