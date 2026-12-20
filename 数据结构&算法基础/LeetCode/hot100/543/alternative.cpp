class Solution {
public:
    int diameterOfBinaryTree(TreeNode* root) {
        if (!root) return 0;
        struct Frame {
            TreeNode* node;
            int stage = 0, left = 0, right = 0;
        };
        vector<Frame> path{{root}};
        int best = 0;
        while (!path.empty()) {
            Frame& f = path.back();
            if (f.stage == 0) {
                ++f.stage;
                if (f.node->left) path.push_back({f.node->left});
            } else if (f.stage == 1) {
                ++f.stage;
                if (f.node->right) path.push_back({f.node->right});
            } else {
                best = max(best, f.left + f.right);
                int height = 1 + max(f.left, f.right);
                path.pop_back();
                if (!path.empty()) {
                    auto& parent = path.back();
                    if (parent.stage == 1)
                        parent.left = height;
                    else
                        parent.right = height;
                }
            }
        }
        return best;
    }
};
