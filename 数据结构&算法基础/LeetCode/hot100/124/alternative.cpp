class Solution {
public:
    int maxPathSum(TreeNode* root) {
        if (!root) return 0;
        struct Frame {
            TreeNode* node;
            int phase = 0;
            int left = 0;
        };
        vector<Frame> path{{root}};
        int best = root->val, gain = 0;
        while (!path.empty()) {
            Frame& f = path.back();
            TreeNode* x = f.node;
            if (f.phase == 0) {
                f.phase = 1;
                if (x->left) {
                    path.push_back({x->left});
                    continue;
                }
            }
            if (f.phase == 1) {
                if (x->left) f.left = gain;
                f.phase = 2;
                if (x->right) {
                    path.push_back({x->right});
                    continue;
                }
            }
            int right = x->right ? gain : 0;
            best = max(best, x->val + f.left + right);
            gain = max(0, x->val + max(f.left, right));
            path.pop_back();
        }
        return best;
    }
};
