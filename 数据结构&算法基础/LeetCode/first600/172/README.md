# 172. 阶乘后的零

中等 · 算法 · [原题](https://leetcode.cn/problems/factorial-trailing-zeroes/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../171/README.md) · [下一题](../173/README.md)

计算 n 的阶乘末尾连续的十进制零的个数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/factorial-trailing-zeroes/submissions/764039031/) | 500/500 | 0 ms | 100.00% | 19 MB | 80.71% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按 5 的幂次统计因子

反复将 n 整除以 5，每次把商累加。第 j 次得到的商就是含至少 j 个因子 5 的数的个数。

### 为什么成立

阶乘中的因子 2 至少和因子 5 一样多，能配出几个 10 由因子 5 决定。一个数含有几个 5 就会在相应的几轮里各被统计一次。

时间复杂度为 `O(log₅(n+1))`，辅助空间为 `O(1)`。

### 边界条件

25 和 125 要贡献多个因子。零的阶乘等于一，结果为零。

### Python 3

```python
class Solution:
    def trailingZeroes(self, n):
        ans = 0
        while n:
            n //= 5
            ans += n
        return ans
```

## C++ 与 Java 的实现细节

尾零来自成对的二和五，其中五更少。对五的各次幂分别计数，能把二十五等数贡献的多个因子全部纳入。时间 O(log₅ n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int trailingZeroes(int n) {
        int count = 0;
        while (n > 0) {
            n /= 5;
            count += n;
        }
        return count;
    }
};
```

### Java

```java
class Solution {
    public int trailingZeroes(int n) {
        int count = 0;
        while (n > 0) {
            n /= 5;
            count += n;
        }
        return count;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
