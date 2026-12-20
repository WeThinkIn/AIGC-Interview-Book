class Solution {
public:
    int maxDepth(Node* root) {
        if (!root) return 0;
        queue<Node*> q;
        q.push(root);
        int depth = 0;
        while (!q.empty()) {
            int k = q.size();
            depth++;
            while (k--) {
                auto p = q.front();
                q.pop();
                for (auto c : p->children)
                    q.push(c);
            }
        }
        return depth;
    }
};
