# 372. 超级次方

中等 · 算法 · [原题](https://leetcode.cn/problems/super-pow/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../371/README.md) · [下一题](../373/README.md)

指数由很长的十进制数字数组表示，求幂对 1337 的余数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/super-pow/submissions/764046144/) | 58/58 | 12 ms | 66.44% | 19.1 MB | 53.43% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/super-pow/submissions/764159276/) | 58/58 | 2 ms | 99.31% | 19 MB | 86.81% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按十进制指数的前缀递推模幂

从高位到低位读入指数。每增加数字 d，就把已有结果取十次方，再乘以底数的 d 次方，全程取模。

### 为什么成立

指数前缀 p 加入 d 后变成 10p+d。幂的乘法法则把新值写成旧幂的十次方乘底数的 d 次方，取模与乘法相容。

时间复杂度为 `O(m)，m 为指数位数`，辅助空间为 `O(1)`。

### 边界条件

数字零也会将原指数扩大十倍，不能跳过。这里无需底数与模数互质。

### Python 3 · 基础解

```python
class Solution:
    def superPow(self, a, b):
        a %= 1337
        value = 1
        for digit in b:
            value = pow(value, 10, 1337) * pow(a, digit, 1337) % 1337
        return value
```

## 先将十进制指数压缩到公共周期

模数 1337 分解为七和一百九十一。两个质数对应的非零幂周期分别整除六和一百九十，因此可以将正指数按它们的最小公倍数 570 缩小。

底数不被某个质因子整除时，费马小定理保证同余指数的幂相同。能被整除时只要指数为正，两边都余零。在两个互质模数下都相等便能得到原模数下的结果。

时间为 O(n)，辅助空间为 O(1)。正指数恰是周期倍数时用 570 代替零，避免把可整除底数的正次幂算成零次幂。

### Python 3 · 对照解

```python
class Solution:
    def superPow(self, a, b):
        r = 0
        for x in b:
            r = (10 * r + x) % 570
        return pow(a, r or 570, 1337) if any(b) else 1
```

## C++ 与 Java 的实现细节

从高位到低位读入指数。追加数字 d 相当于旧指数乘十再加 d，当前幂先取十次方，再乘底数的 d 次方。每步及时取模，不要求底数与模数互质。时间 O(位数)，空间 O(1)。

### C++

```cpp
class Solution {
    int power(int x, int n) {
        int ans = 1;
        while (n > 0) {
            if ((n & 1) != 0) ans = ans * x % 1337;
            x = x * x % 1337;
            n >>= 1;
        }
        return ans;
    }

public:
    int superPow(int a, vector<int>& b) {
        a %= 1337;
        int ans = 1;
        for (int d : b)
            ans = power(ans, 10) * power(a, d) % 1337;
        return ans;
    }
};
```

### Java

```java
class Solution {
    private int power(int x, int n) {
        int ans = 1;
        while (n > 0) {
            if ((n & 1) != 0) ans = ans * x % 1337;
            x = x * x % 1337;
            n >>= 1;
        }
        return ans;
    }
    public int superPow(int a, int[] b) {
        a %= 1337;
        int ans = 1;
        for (int d : b)
            ans = power(ans, 10) * power(a, d) % 1337;
        return ans;
    }
}
```

## 本地复核

基础解 通过 3 + 76 组、对照解 通过 3 + 76 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
