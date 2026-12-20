class Solution:
    def cloneGraph(self, node):
        if not node:
            return None
        copies = {node: Node(node.val)}
        todo = [node]
        while todo:
            src = todo.pop()
            adj = copies[src].neighbors
            for dst in src.neighbors:
                if dst not in copies:
                    copies[dst] = Node(dst.val)
                    todo.append(dst)
                adj.append(copies[dst])
        return copies[node]
