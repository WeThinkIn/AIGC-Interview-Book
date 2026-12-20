class Solution {
public:
    TreeNode* buildTree(vector<int>& preorder, vector<int>& inorder) {
        if (preorder.empty()) return nullptr;
        unordered_map<int, int> pos;
        int n = inorder.size();
        pos.reserve(n);
        for (int i = 0; i < n; i++)
            pos[inorder[i]] = i;
        TreeNode* root = new TreeNode(preorder[0]);
        struct Part {
            TreeNode* node;
            int start, lo, hi;
        };
        vector<Part> todo{{root, 0, 0, n}};
        while (!todo.empty()) {
            auto [node, start, lo, hi] = todo.back();
            todo.pop_back();
            int mid = pos.at(node->val);
            if (mid + 1 < hi) {
                int j = start + mid - lo + 1;
                node->right = new TreeNode(preorder[j]);
                todo.push_back({node->right, j, mid + 1, hi});
            }
            if (lo < mid) {
                node->left = new TreeNode(preorder[start + 1]);
                todo.push_back({node->left, start + 1, lo, mid});
            }
        }
        return root;
    }
};
