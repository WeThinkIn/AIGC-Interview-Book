# 204. 计数质数

中等 · 算法 · [原题](https://leetcode.cn/problems/count-primes/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../203/README.md) · [下一题](../205/README.md)

统计严格小于给定整数 n 的质数数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/count-primes/submissions/764039533/) | 182/182 | 65 ms | 97.84% | 22.4 MB | 99.62% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只保存奇数的埃拉托斯特尼筛

单独计算质数二。数组下标 i 表示奇数 2i+1，对每个尚未排除的奇数质数，从它的平方开始，用等差切片批量标记奇数倍。

### 为什么成立

所有小于 p² 的合数倍已经被更小因子排除，且合数至少有一个因子不超过自身平方根。因此筛到 n−1 的平方根即可。

时间复杂度为 `O(n log log n)`，辅助空间为 `O(n)`。

### 边界条件

上界 n 不纳入结果，数字一也必须排除。奇数值间隔 2p 转换成数组下标后只需步长 p。

### Python 3

```python
from math import isqrt


class Solution:
    def countPrimes(self, n):
        if n <= 2:
            return 0
        size = n // 2
        sieve = bytearray([1]) * size
        sieve[0] = 0
        for p in range(3, isqrt(n - 1) + 1, 2):
            if sieve[p >> 1]:
                start = p * p >> 1
                sieve[start::p] = bytes((size - 1 - start) // p + 1)
        return 1 + sieve.count(1)
```

## C++ 与 Java 的实现细节

仅存奇数槽位，初始把一的位置用于计入素数二。从每个奇素数的平方开始以两倍素数为步长划掉倍数，首次划掉才扣减。时间 O(n log log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int countPrimes(int n) {
        if (n < 3) return 0;
        vector<bool> composite(n / 2);
        int count = n / 2;
        for (int i = 3; i <= ((n - 1) / i); i += 2) {
            if (composite[i / 2]) continue;
            for (int j = i * i; j < n; j += 2 * i)
                if (!composite[j / 2]) {
                    composite[j / 2] = true;
                    count--;
                }
        }
        return count;
    }
};
```

### Java

```java
class Solution {
    public int countPrimes(int n) {
        if (n < 3)
            return 0;
        boolean[] composite = new boolean[n / 2];
        int count = n / 2;
        for (int i = 3; i <= ((n - 1) / i); i += 2) {
            if (composite[i / 2])
                continue;
            for (int j = i * i; j < n; j += 2 * i)
                if (!composite[j / 2]) {
                    composite[j / 2] = true;
                    count--;
                }
        }
        return count;
    }
}
```

## 本地复核

Python 3 通过 3 + 64 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
