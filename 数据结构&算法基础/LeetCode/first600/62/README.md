# 62. 不同路径

中等 · 算法 · [原题](https://leetcode.cn/problems/unique-paths/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../61/README.md) · [下一题](../63/README.md)

从 m×n 网格左上角走到右下角，每步只能向下或向右，求不同路径总数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764030866/) | 70/70 | 0 ms | 100.00% | 19.1 MB | 58.29% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764169973/) | 70/70 | 0 ms | 100.00% | 7.5 MB | 99.96% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764170033/) | 70/70 | 0 ms | 100.00% | 41.5 MB | 44.13% |

</div>

## 选择向下移动出现在哪些步

每条路径都需要 m−1 步向下和 n−1 步向右。只要在总共 m+n−2 个位置中选出向下的步，其余位置就确定为向右。直接调用精确整数的组合数函数。

### 为什么成立

移动序列唯一决定一条路径，每条合法路径也给出唯一的选择集合，因此总数就是 C(m+n−2,m−1)。可以选择两种方向中较少的一种来计算。

时间复杂度为 `O(min(m,n)) 次乘除的组合数上界`，辅助空间为 `O(1) 个计数变量`。

### 边界条件

单行或单列都只有一条路径。若扩展到含障碍网格，移动序列可能穿过障碍，组合数公式就不再适用。大整数运算成本还取决于位数。

### Python 3

```python
from math import comb


class Solution:
    def uniquePaths(self, m, n):
        return comb(m + n - 2, m - 1)
```

## C++ 与 Java 的实现细节

把路径视为固定步数中选择向下走的位置。乘除交替计算组合数，每一步都是整数。题目给定结果范围内使用 64 位中间量，时间 O(min(m,n))，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int uniquePaths(int m, int n) {
        int r = min(m, n) - 1, total = m + n - 2;
        long long value = 1;
        for (int i = 1; i <= r; i++) value = value * (total - r + i) / i;
        return (int)value;
    }
};
```

### Java

```java
class Solution {
    public int uniquePaths(int m, int n) {
        int r = Math.min(m, n) - 1, total = m + n - 2;
        long value = 1;
        for (int i = 1; i <= r; i++) value = value * (total - r + i) / i;
        return (int) value;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
