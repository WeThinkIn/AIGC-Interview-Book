# 270. 最接近的二叉搜索树值

简单 · 算法 · [原题](https://leetcode.cn/problems/closest-binary-search-tree-value/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../269/README.md) · [下一题](../271/README.md)

在二叉搜索树中找最接近目标的值，等距时返回更小的值。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0270.Closest%20Binary%20Search%20Tree%20Value/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 沿搜索路径更新最小距离与平局值

比较当前节点和历史最优值到目标的距离，用数值本身打破平局，再沿目标所在一侧继续。

### 为什么成立

若当前值大于目标，右子树所有值都比当前更远。反向同理。被舍弃的子树不可能改善答案。

时间复杂度为 `O(h)`，辅助空间为 `O(1)`。

### 边界条件

目标落在树的取值范围之外时，搜索会一直走向对应的极端值。

### Python 3

```python
class Solution:
    def closestValue(self, root, target):
        best = root.val
        while root:
            x = root.val
            if (abs(x - target), x) < (abs(best - target), best):
                best = x
            if x == target:
                break
            root = root.left if x > target else root.right
        return best
```

## C++ 与 Java 的实现细节

沿查找目标值的路径更新最接近的候选。距离相等时选数值较小者。未访问的另一侧不可能更接近目标。时间 O(h)，空间 O(1)。

### C++

```cpp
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
```

### Java

```java
class Solution {
    public int closestValue(TreeNode root, double target) {
        int best = root.val;
        while (root != null) {
            int x = root.val;
            double d = Math.abs(x - target), old = Math.abs(best - target);
            if (d < old || (d == old && x < best)) best = x;
            root = x > target ? root.left : root.right;
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 175 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
