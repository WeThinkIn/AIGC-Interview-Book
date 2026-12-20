# 62. 不同路径

Hot 100 · 第 91 题 · 多维动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/unique-paths/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../32/README.md) · [下一题](../64/README.md)

从网格左上角走到右下角，求不同路径的总数。

**数据范围与要求**　网格的行数与列数各为 1 到 100。只能向右或向下移动，题目保证合法输入的答案不超过 2×10⁹。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 73.60 个百分点，内存击败率低 30.25 个百分点。若优先内存，可看[对照解](variant.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764030866/) | 70/70 | 0 ms | 100.00% | 19.1 MB | 58.29% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764232554/) | 70/70 | 1 ms | 26.40% | 19 MB | 88.54% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764169973/) | 70/70 | 0 ms | 100.00% | 7.5 MB | 99.96% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764232595/) | 70/70 | 0 ms | 100.00% | 8 MB | 86.70% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764170033/) | 70/70 | 0 ms | 100.00% | 41.5 MB | 44.13% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/unique-paths/submissions/764232642/) | 70/70 | 0 ms | 100.00% | 41.4 MB | 72.47% |

</div>

## 选择向下移动出现在哪些步

每条路径都需要 m−1 步向下和 n−1 步向右。只要在总共 m+n−2 个位置中选出向下的步，其余位置就确定为向右。直接调用精确整数的组合数函数。

### 手推一例

输入为 `m = 3`，`n = 4`。

输出 `10`。

走到右下角必须向下两步、向右三步。只要在五步里选出哪两步向下，路径就唯一确定，共有 10 种选法。

### 为什么成立

移动序列唯一决定一条路径，每条合法路径也给出唯一的选择集合，因此总数就是 C(m+n−2,m−1)。可以选择两种方向中较少的一种来计算。

时间复杂度为 `O(min(m,n)) 次乘除的组合数上界`，辅助空间为 `O(1) 个计数变量`。

### 边界条件

单行或单列都只有一条路径。若扩展到含障碍网格，移动序列可能穿过障碍，组合数公式就不再适用。大整数运算成本还取决于位数。

### 如何选解法

没有障碍时，每条路径都包含固定次数的向下和向右移动，直接选择哪些步向下即可。若加入障碍或限制某些格子的进入方向，上述组合计数就失效了。滚动数组可以逐格处理这些局部条件，辅助空间为 O(min(m,n))。

### Python 3 · 基础解

```python
from math import comb


class Solution:
    def uniquePaths(self, m, n):
        return comb(m + n - 2, m - 1)
```

## Python 3 · 仅保留较短维度的一行路径数

第一行和第一列都只能直走。按行扫描时，数组当前位置仍是来自上方的路径数，前一列已经更新为来自左方的路径数，相加就是当前格子的路径总数。利用行列对称性把短边作为行宽。时间 O(mn)，辅助空间 O(min(m,n))。

### Python 3 · 对照解

```python
class Solution:
    def uniquePaths(self, m, n):
        width = min(m, n)
        row = [1] * width
        for _ in range(1, max(m, n)):
            for j in range(1, width):
                row[j] += row[j - 1]
        return row[-1]
```

## C++ 与 Java 的实现细节

把路径视为固定步数中选择向下走的位置。乘除交替计算组合数，每一步都是整数。题目给定结果范围内使用 64 位中间量，时间 O(min(m,n))，空间 O(1)。

### C++ · 基础解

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

## C++ · 仅保留较短维度的一行路径数

第一行和第一列都只能直走。按行扫描时，数组当前位置仍是来自上方的路径数，前一列已经更新为来自左方的路径数，相加就是当前格子的路径总数。利用行列对称性把短边作为行宽。时间 O(mn)，辅助空间 O(min(m,n))。

### C++ · 对照解

```cpp
class Solution {
public:
    int uniquePaths(int m, int n) {
        int cols = min(m, n), rows = max(m, n);
        vector<int> dp(cols, 1);
        for (int i = 1; i < rows; i++)
            for (int j = 1; j < cols; j++)
                dp[j] += dp[j - 1];
        return dp.back();
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 仅保留较短维度的一行路径数

第一行和第一列都只能直走。按行扫描时，数组当前位置仍是来自上方的路径数，前一列已经更新为来自左方的路径数，相加就是当前格子的路径总数。利用行列对称性把短边作为行宽。时间 O(mn)，辅助空间 O(min(m,n))。

### Java · 对照解

```java
class Solution {
    public int uniquePaths(int m, int n) {
        int cols = Math.min(m, n), rows = Math.max(m, n);
        int[] dp = new int[cols];
        Arrays.fill(dp, 1);
        for (int i = 1; i < rows; i++)
            for (int j = 1; j < cols; j++)
                dp[j] += dp[j - 1];
        return dp[cols - 1];
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 1,773 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 62` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
