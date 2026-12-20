# 279. 完全平方数

Hot 100 · 第 84 题 · 动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/perfect-squares/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../198/README.md) · [下一题](../322/README.md)

求正整数 n 至少需要几个完全平方数相加才能得到。

**数据范围与要求**　正整数 n 在 1 到 10,000 之间。可重复使用同一个正平方数，取和为 n 时所需的最少项数。

Python 3 本次推荐[基础解](main.py)。时间击败率并列最高，按内存击败率选出。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 0.40 个百分点，内存击败率低 0.67 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/perfect-squares/submissions/764030502/) | 589/589 | 0 ms | 100.00% | 19.2 MB | 52.91% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/perfect-squares/submissions/764235983/) | 589/589 | 0 ms | 100.00% | 19.3 MB | 44.79% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/perfect-squares/submissions/764184988/) | 589/589 | 0 ms | 100.00% | 8 MB | 99.63% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/perfect-squares/submissions/764236001/) | 589/589 | 0 ms | 100.00% | 7.9 MB | 99.97% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/perfect-squares/submissions/764185035/) | 589/589 | 1 ms | 99.60% | 41.7 MB | 99.37% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/perfect-squares/submissions/764236016/) | 589/589 | 0 ms | 100.00% | 41.8 MB | 98.70% |

</div>

## 用平方和定理把候选个数限制为四类

先判断 n 是否为完全平方。除尽因子 4 后，若余数对 8 取模等于 7，则由勒让德三平方定理必须用四项。其余情况枚举第一项，检查剩余数能否写成一个平方。

### 手推一例

输入为 `n = 12`。

输出 `3`。

12 不是平方数。减去不超过它的平方数 1、4 或 9，余数分别为 11、8、3，都不是平方数。三个 4 恰好能凑成 12，所以最少需要三个。

### 为什么成立

拉格朗日四平方定理给出四项上界。不能表示为三平方之和的正整数恰为 4ᵃ(8b+7)。两个平方的和若能被 4 整除，两项底数都为偶数，因此除尽因子 4 也不影响两平方判定。排除 1、2、4 后只剩 3。

时间复杂度为 `O(√n) 次整数平方检查`，辅助空间为 `O(1) 个整数`。

### 边界条件

使用 isqrt 做整数判断，避免浮点舍入。该循环要求 n 为正，若扩展到零必须先返回零。

### 如何选解法

若只求最少个数，可以先排除一个平方数和必须使用四个平方数的情况，再判断能否拆成两个平方数。枚举一个根并判断余量，或从两端同步寻找平方和，都只需 O(√n) 次尝试。若要列出每一步的拆分，保存前驱的动态规划更容易回溯。

### Python 3 · 基础解

```python
from math import isqrt


class Solution:
    def numSquares(self, n):
        def square(x):
            return isqrt(x) ** 2 == x

        if square(n):
            return 1
        # 勒让德三平方定理排除 4^a(8b+7)。
        while n % 4 == 0:
            n //= 4
        if n % 8 == 7:
            return 4
        for i in range(1, isqrt(n) + 1):
            if square(n - i * i):
                return 2
        return 3
```

## Python 3 · 用双指针寻找两个平方数

先排除完全平方数，再除尽 4 的因子。若余数形如 8b+7，三平方定理与四平方定理给出答案 4。其余情况枚举两端的平方数之和，过小就增大左端，过大就减小右端。若无匹配，所需个数只能是 3。每个指针只走 O(√n) 步，辅助空间 O(1)。

### Python 3 · 对照解

```python
from math import isqrt


class Solution:
    def numSquares(self, n):
        while n % 4 == 0:
            n //= 4
        hi = isqrt(n)
        if hi * hi == n:
            return 1
        if n % 8 == 7:
            return 4
        lo = 1
        while lo <= hi:
            s = lo * lo + hi * hi
            if s == n:
                return 2
            if s < n:
                lo += 1
            else:
                hi -= 1
        return 3
```

## C++ 与 Java 的实现细节

先检查完全平方数。勒让德三平方定理给出恰需四项的形式 4ᵃ(8b+7)，其余只要再枚举是否能表示成两项。时间 O(√n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
    bool square(int n) {
        int x = sqrt(n);
        return x * x == n;
    }

public:
    int numSquares(int n) {
        if (square(n)) return 1;
        while (n % 4 == 0) n /= 4;
        if (n % 8 == 7) return 4;
        for (int i = 1; i * i < n; i++)
            if (square(n - i * i)) return 2;
        return 3;
    }
};
```

## C++ · 用双指针寻找两个平方数

先排除完全平方数，再除尽 4 的因子。若余数形如 8b+7，三平方定理与四平方定理给出答案 4。其余情况枚举两端的平方数之和，过小就增大左端，过大就减小右端。若无匹配，所需个数只能是 3。每个指针只走 O(√n) 步，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int numSquares(int n) {
        while (n % 4 == 0)
            n /= 4;
        int lo = 1, hi = (int)sqrt(n);
        if (hi * hi == n) return 1;
        if (n % 8 == 7) return 4;
        while (lo <= hi) {
            int total = lo * lo + hi * hi;
            if (total == n) return 2;
            if (total < n)
                ++lo;
            else
                --hi;
        }
        return 3;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private boolean square(int n) {
        int x = (int) Math.sqrt(n);
        return x * x == n;
    }
    public int numSquares(int n) {
        if (square(n))
            return 1;
        while (n % 4 == 0) n /= 4;
        if (n % 8 == 7)
            return 4;
        for (int i = 1; i * i < n; i++)
            if (square(n - i * i))
                return 2;
        return 3;
    }
}
```

## Java · 用双指针寻找两个平方数

先排除完全平方数，再除尽 4 的因子。若余数形如 8b+7，三平方定理与四平方定理给出答案 4。其余情况枚举两端的平方数之和，过小就增大左端，过大就减小右端。若无匹配，所需个数只能是 3。每个指针只走 O(√n) 步，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int numSquares(int n) {
        while (n % 4 == 0)
            n /= 4;
        int lo = 1, hi = (int) Math.sqrt(n);
        if (hi * hi == n) return 1;
        if (n % 8 == 7) return 4;
        while (lo <= hi) {
            int total = lo * lo + hi * hi;
            if (total == n) return 2;
            if (total < n)
                ++lo;
            else
                --hi;
        }
        return 3;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 202 组、Python 3 · 对照解 通过 2 + 202 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 10,000 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 279` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
