class Solution:
    def validWordAbbreviation(self, word, abbr):
        i = j = 0
        while j < len(abbr):
            if abbr[j].isdigit():
                if abbr[j] == "0":
                    return False
                size = 0
                while j < len(abbr) and abbr[j].isdigit():
                    size = size * 10 + int(abbr[j])
                    if i + size > len(word):
                        return False
                    j += 1
                i += size
            else:
                if i == len(word) or abbr[j] != word[i]:
                    return False
                i += 1
                j += 1
        return i == len(word)
