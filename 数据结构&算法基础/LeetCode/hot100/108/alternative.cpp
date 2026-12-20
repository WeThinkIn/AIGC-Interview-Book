class Solution {
    TreeNode* build(const int*& next, int size) {
        if (size == 1) return new TreeNode(*next++);
        int left = size / 2;
        TreeNode* a = build(next, left);
        TreeNode* root = new TreeNode(*next++);
        root->left = a;
        int right = size - left - 1;
        if (right) root->right = build(next, right);
        return root;
    }

public:
    TreeNode* sortedArrayToBST(vector<int>& nums) {
        if (nums.empty()) return nullptr;
        const int* next = nums.data();
        return build(next, nums.size());
    }
};
