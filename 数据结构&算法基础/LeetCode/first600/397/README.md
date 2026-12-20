# 397. 整数替换

中等 · 算法 · [原题](https://leetcode.cn/problems/integer-replacement/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../396/README.md) · [下一题](../398/README.md)

偶数必须减半，奇数可加一或减一，求到达一的最少步数。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/integer-replacement/submissions/764047563/) | 47/47 | 1 ms | 31.71% | 18.9 MB | 100.00% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/integer-replacement/submissions/764159577/) | 47/47 | 0 ms | 100.00% | 19.1 MB | 54.55% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 奇数时优先走向四的倍数

偶数直接右移。奇数若末两位为 01 就减一，末两位为 11 就加一，唯独 3 直接减一。

### 为什么成立

记最少次数为 f，则 f(2a)=1+f(a)，f(2a+1)=2+min(f(a),f(a+1))。由这两式归纳可得相邻正整数的最少次数相差至多一。因此奇数 2a+1 大于一时，它所需的次数不会少于左右两个偶数中的任何一个。奇数调整并减半后，两种候选相邻，优先选其中的偶数即可。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

3 减半前若走向 4 会多一步，须选 2。Python 能容纳最大有符号整数加一后的值。

### Python 3 · 基础解

```python
class Solution:
    def integerReplacement(self, n):
        steps = 0
        while n != 1:
            if not n & 1:
                n >>= 1
            elif n == 3 or n & 3 == 1:
                n -= 1
            else:
                n += 1
            steps += 1
        return steps
```

## 把连续的除二操作批量移位

奇数优先转向四的倍数，三单独减一。之后用最低置位的下标统计末尾零数，一次性消去所有必做的除二操作。

偶数只能减半。奇数的两个选择在减半后变成相邻整数，偶数侧可以直接再减半，奇数侧要先加减一，最多能与它打平。三的较小分支已抵达一，所以例外。

时间为 O(log n)，辅助空间为 O(1)。到达一时退出。中间值可能超过有符号三十二位，Python 整数可以直接处理。

### Python 3 · 对照解

```python
class Solution:
    def integerReplacement(self, n):
        steps = 0
        while n > 1:
            if n & 1:
                n += 1 if n > 3 and n & 2 else -1
                steps += 1
            shifts = (n & -n).bit_length() - 1
            n >>= shifts
            steps += shifts
        return steps
```

## C++ 与 Java 的实现细节

偶数直接折半。奇数优先让末两位变成零，唯独 3 直接减一更短。先扩展到 64 位以容纳最大正整数加一。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int integerReplacement(int n) {
        long long x = n;
        int count = 0;
        while (x > 1) {
            if ((x & 1) == 0)
                x >>= 1;
            else if (x == 3 || (x & 3) == 1)
                x--;
            else
                x++;
            count++;
        }
        return count;
    }
};
```

### Java

```java
class Solution {
    public int integerReplacement(int n) {
        long x = n;
        int count = 0;
        while (x > 1) {
            if ((x & 1) == 0)
                x >>= 1;
            else if (x == 3 || (x & 3) == 1)
                x--;
            else
                x++;
            count++;
        }
        return count;
    }
}
```

## 本地复核

基础解 通过 3 + 1076 组、对照解 通过 3 + 1076 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
