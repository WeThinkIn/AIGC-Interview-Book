class Solution:
    def largestValues(self, root):
        layer = [root] if root else []
        answer = []
        while layer:
            answer.append(max(node.val for node in layer))
            layer = [
                child for node in layer for child in (node.left, node.right) if child
            ]
        return answer
