class Solution:
    def levelOrder(self, root):
        if not root:
            return []
        layer = [root]
        answer = []
        while layer:
            answer.append([node.val for node in layer])
            layer = [child for node in layer for child in node.children]
        return answer
