# 255. 验证二叉搜索树的前序遍历序列

中等 · 算法 · [原题](https://leetcode.cn/problems/verify-preorder-sequence-in-binary-search-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../254/README.md) · [下一题](../256/README.md)

验证一个互不相同的整数序列是否可能是二叉搜索树的前序遍历。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0255.Verify%20Preorder%20Sequence%20in%20Binary%20Search%20Tree/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 以单调栈跟踪仍可进入的祖先区间

栈内保存尚未转入右侧的祖先。新值较大时依次退出无法继续下降的节点，最后退出的值成为后续节点的下界。

### 为什么成立

转入一个祖先的右子树后，后面不能再出现比该祖先小的值。满足下界时，新值可以成为当前栈顶的左孩子或最后弹出节点的右孩子。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

题设键互异。每个值最多入栈一次和出栈一次，即便树退化成长链也只线性扫描。

### Python 3

```python
class Solution:
    def verifyPreorder(self, preorder):
        low = float("-inf")
        path = []
        for x in preorder:
            if x < low:
                return False
            while path and x > path[-1]:
                low = path.pop()
            path.append(x)
        return True
```

## C++ 与 Java 的实现细节

用已扫描的数组前缀充当祖先栈。当前值比栈顶大时进入某个祖先的右子树，被弹出的最后一个值成为后续元素的下界。题面键互异。时间 O(n)，额外空间 O(1)，会改写输入。

### C++

```cpp
class Solution {
public:
    bool verifyPreorder(vector<int>& preorder) {
        int size = 0;
        long long low = (long long)INT_MIN - 1;
        for (int x : preorder) {
            if (x <= low) return false;
            while (size > 0 && x > preorder[size - 1])
                low = preorder[--size];
            preorder[size++] = x;
        }
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean verifyPreorder(int[] preorder) {
        int size = 0;
        long low = (long) Integer.MIN_VALUE - 1;
        for (int x : preorder) {
            if (x <= low) return false;
            while (size > 0 && x > preorder[size - 1])
                low = preorder[--size];
            preorder[size++] = x;
        }
        return true;
    }
}
```

## 本地复核

Python 3 通过 5040 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
