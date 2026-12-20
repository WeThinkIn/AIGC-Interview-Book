class Solution {
public:
    int closestValue(TreeNode* root, double target) {
        int best = root->val;
        while (root != nullptr) {
            int x = root->val;
            double d = abs(x - target), old = abs(best - target);
            if (d < old || (d == old && x < best)) best = x;
            root = x > target ? root->left : root->right;
        }
        return best;
    }
};
