# 343. 整数拆分

中等 · 算法 · [原题](https://leetcode.cn/problems/integer-break/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../342/README.md) · [下一题](../344/README.md)

将正整数拆成至少两个正整数之和，使各项乘积最大。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/integer-break/submissions/764045335/) | 50/50 | 0 ms | 100.00% | 19.1 MB | 41.81% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 优先拆成多个三，余一时改成两个二

长度至少为五时先切出三。余下长度恰为四时保留四或切成两个二。按除以三的余数计算三的数量和最后的乘数。

### 为什么成立

对 x 至少为五，有 3(x−3)>x。长度为一会降低乘积，三个二也不如两个三，因此最优划分只需若干个三和至多两个二。

时间复杂度为 `题设整数范围内 O(log n)`，辅助空间为 `题设范围内 O(1)`。

### 边界条件

输入二和三时必须继续拆分，分别返回一和二。拆分更大的数时不要留下单独的一。

### Python 3

```python
class Solution:
    def integerBreak(self, bamboo_len):
        if bamboo_len <= 3:
            return bamboo_len - 1
        q, r = divmod(bamboo_len, 3)
        return 3 ** (q - (r == 1)) * (1, 4, 2)[r]
```

## C++ 与 Java 的实现细节

大于四的部分拆出一个 3 会增大乘积。最后保留 2、3 或 4，避免留下单独的 1。原数小于四时必须至少拆一次。循环 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int integerBreak(int n) {
        if (n <= 3) return n - 1;
        int product = 1;
        while (n > 4) {
            product *= 3;
            n -= 3;
        }
        return product * n;
    }
};
```

### Java

```java
class Solution {
    public int integerBreak(int n) {
        if (n <= 3) return n - 1;
        int product = 1;
        while (n > 4) {
            product *= 3;
            n -= 3;
        }
        return product * n;
    }
}
```

## 本地复核

Python 3 通过 2 + 70 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
