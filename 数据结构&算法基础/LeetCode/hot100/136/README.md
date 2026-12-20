# 136. 只出现一次的数字

Hot 100 · 第 96 题 · 技巧

简单 · 算法 · [原题](https://leetcode.cn/problems/single-number/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../72/README.md) · [下一题](../169/README.md)

找出数组中只出现一次的整数。

**数据范围与要求**　有 1 到 30,000 个整数，每项在 −30,000 到 30,000 之间。恰有一个数出现一次，其他数均出现两次。要求线性时间和常数额外空间。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。表中同为 99.88% 的时间击败率，展开后为基础解 99.8823%、对照解 99.8813%。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764031120/) | 61/61 | 1 ms | 67.71% | 20.9 MB | 54.56% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764032359/) | 61/61 | 2 ms | 61.82% | 21 MB | 44.51% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764172138/) | 61/61 | 0 ms | 100.00% | 20.1 MB | 89.67% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764234626/) | 61/61 | 0 ms | 100.00% | 20 MB | 99.99% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764172196/) | 61/61 | 1 ms | 99.88% | 46 MB | 90.78% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764234649/) | 61/61 | 1 ms | 99.88% | 46.1 MB | 64.48% |

</div>

## 对所有整数做异或归约

用零作为初值，遍历所有数并把它们逐个异或进同一个变量。

### 手推一例

输入为 `nums = [5,-2,8,5,-2]`。

输出 `8`。

异或满足交换律，相同的两个 5 和两个 −2 分别抵消为零，最后只留下 8。负数也满足相同的抵消规则。

### 为什么成立

异或满足结合律和交换律。相同两个整数异或得到零，任意整数与零异或仍为自身，因此全部成对元素抵消后只剩目标值。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 个整数`。

### 边界条件

负数也能参与配对抵消。如果其余数字出现三次，一次异或归约不再成立。

### 如何选解法

每个重复数字恰好出现两次，相同值的异或会互相抵消，分成多组异或后再合并也成立。题面要求线性时间和常数额外空间。若改成其余数字均出现三次，直接异或就会保留这些数的一份贡献。

### Python 3 · 基础解

```python
class Solution:
    def singleNumber(self, nums):
        unique = 0
        for x in nums:
            unique ^= x
        return unique
```

## 用内建归约逐项异或

将异或运算作为二元归约传给 reduce，保留一个当前累积值。

异或满足交换律和结合律，一对相同数字异或后为零。最终只留下没有配对的值。

时间为 O(n)，辅助空间为 O(1)。题目保证非空。若程序需要处理空数组，可传入初始值并单独定义空数组语义。

### Python 3 · 对照解

```python
from functools import reduce
from operator import xor


class Solution:
    def singleNumber(self, nums):
        return reduce(xor, nums)
```

## C++ 与 Java 的实现细节

异或满足交换律与结合律，每对相等的数都抵消为零，最后保留单独出现的值。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int singleNumber(vector<int>& nums) {
        int value = 0;
        for (int x : nums) value ^= x;
        return value;
    }
};
```

## C++ · 将异或累积拆成四条独立的计算链

异或满足结合律和交换律。即使两个相同的数先进入不同的累积变量，最后合并时仍会抵消。每轮处理四项，末尾不足四项的部分单独处理。时间 O(n)，辅助空间 O(1)。独立计算链能否提速取决于编译器和处理器。

### C++ · 对照解

```cpp
class Solution {
public:
    int singleNumber(vector<int>& nums) {
        int n = nums.size(), a = 0, b = 0, c = 0, d = 0, i = 0;
        for (; i + 3 < n; i += 4) {
            a ^= nums[i];
            b ^= nums[i + 1];
            c ^= nums[i + 2];
            d ^= nums[i + 3];
        }
        int result = (a ^ b) ^ (c ^ d);
        while (i < n)
            result ^= nums[i++];
        return result;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int singleNumber(int[] nums) {
        int value = 0;
        for (int x : nums) value ^= x;
        return value;
    }
}
```

## Java · 将异或累积拆成四条独立的计算链

异或满足结合律和交换律。即使两个相同的数先进入不同的累积变量，最后合并时仍会抵消。每轮处理四项，末尾不足四项的部分单独处理。时间 O(n)，辅助空间 O(1)。独立计算链能否提速取决于编译器和处理器。

### Java · 对照解

```java
class Solution {
    public int singleNumber(int[] nums) {
        int n = nums.length, a = 0, b = 0, c = 0, d = 0, i = 0;
        for (; i + 3 < n; i += 4) {
            a ^= nums[i];
            b ^= nums[i + 1];
            c ^= nums[i + 2];
            d ^= nums[i + 3];
        }
        int result = (a ^ b) ^ (c ^ d);
        while (i < n)
            result ^= nums[i++];
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 2,617 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 136` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
