# 96. 不同的二叉搜索树

中等 · 算法 · [原题](https://leetcode.cn/problems/unique-binary-search-trees/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../95/README.md) · [下一题](../97/README.md)

求 n 个不同有序键能够构成多少种二叉搜索树。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/unique-binary-search-trees/submissions/764036300/) | 19/19 | 0 ms | 100.00% | 19.1 MB | 46.41% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用卡特兰数计算不同树形数量

令 C₀=1。根节点左侧可以有 0 到 n−1 个节点。左右形状独立，得到递推 Cₙ=Σ CᵢCₙ₋₁₋ᵢ，直接使用对应的卡特兰数公式。

### 为什么成立

把递推写成生成函数 C(x)=1+xC(x)²。选择常数项为 1 的根，展开 (1−√(1−4x))/(2x)，第 n 项系数为 C(2n,n)/(n+1)，正好是所求数量。

时间复杂度为 `O(n) 次乘除的上界`，辅助空间为 `O(1) 个计数变量`。

### 边界条件

空子树贡献一种形状。使用整数整除，避免浮点计算带来的舍入误差。复杂度按题设范围的整数运算估计。

### Python 3

```python
from math import comb


class Solution:
    def numTrees(self, n: int) -> int:
        return comb(2 * n, n) // (n + 1)
```

## C++ 与 Java 的实现细节

把不同根位置的左右子树组合数识别为卡特兰数。用相邻两项的比值迭代更新，乘法先提升到 64 位再整除。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int numTrees(int n) {
        long long count = 1;
        for (int k = 1; k <= n; k++) count = count * (4 * k - 2) / (k + 1);
        return (int)count;
    }
};
```

### Java

```java
class Solution {
    public int numTrees(int n) {
        long count = 1;
        for (int k = 1; k <= n; k++) count = count * (4 * k - 2) / (k + 1);
        return (int) count;
    }
}
```

## 本地复核

Python 3 通过 2 + 19 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
