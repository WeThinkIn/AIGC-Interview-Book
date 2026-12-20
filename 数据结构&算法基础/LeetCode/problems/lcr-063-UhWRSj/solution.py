class Solution:
    def replaceWords(self, dictionary, sentence):
        trie = {}
        for base in dictionary:
            node = trie
            for c in base:
                if "" in node:
                    break
                node = node.setdefault(c, {})
            else:
                node[""] = base

        def replace(word):
            node = trie
            for c in word:
                if c not in node:
                    break
                node = node[c]
                if "" in node:
                    return node[""]
            return word

        return " ".join(map(replace, sentence.split()))
