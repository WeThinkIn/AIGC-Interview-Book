# 137. 只出现一次的数字 II

中等 · 算法 · [原题](https://leetcode.cn/problems/single-number-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../136/README.md) · [下一题](../138/README.md)

除一个数字只出现一次外，其余数字均出现三次，找出例外。

Python 3 推荐先看[基础解](main.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/single-number-ii/submissions/764038021/) | 16/16 | 5 ms | 61.90% | 21.1 MB | 12.04% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/single-number-ii/submissions/764158699/) | 16/16 | 6 ms | 59.64% | 20.7 MB | 51.39% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 两个位掩码并行统计模三余数

ones 和 twos 分别记录某一位出现 1 的次数对三取余为一或二。读到的新位为零就保持状态，为一就让对应状态循环前进。

### 为什么成立

每一位只有 00、01、10 三种有效状态。三次相同的输入对任何状态的净影响都为零，所以最终余数为一的位恰好拼成所求整数。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

第二个掩码依赖刚更新的第一个掩码。负数的符号位也参与相同循环，无需单独枚举三十二位。

### Python 3 · 基础解

```python
class Solution:
    def singleNumber(self, nums):
        ones = twos = 0
        for x in nums:
            ones = (ones ^ x) & ~twos
            twos = (twos ^ x) & ~ones
        return ones
```

## 二进制计数器到三时同时清空两位

把所有数的同一位分别相加，用两个整数保存每个位的低位与高位。先合并低位进位，再对高低同时为一的位置清零。

每一位只会依次经过零、一、二三个状态。第三个一到来时计数达到三，按掩码清零。重复三次的各位全部抵消，低位掩码最终恰好是单独出现的数。

时间为 O(n)，辅助空间为 O(1)。所有位并行处理，使用固定数量的整数。负数在 Python 的符号扩展下也遵循同样的逐位计数。

### Python 3 · 对照解

```python
class Solution:
    def singleNumber(self, nums):
        low = high = 0
        for x in nums:
            high |= low & x
            low ^= x
            erase = ~(low & high)
            low &= erase
            high &= erase
        return low
```

## C++ 与 Java 的实现细节

两个掩码并行记录每个二进制位出现次数对三取余后的状态。第三次出现时该位清零，所有成组三次的值都会消去。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int singleNumber(vector<int>& nums) {
        int once = 0, twice = 0;
        for (int x : nums) {
            once = (once ^ x) & ~twice;
            twice = (twice ^ x) & ~once;
        }
        return once;
    }
};
```

### Java

```java
class Solution {
    public int singleNumber(int[] nums) {
        int once = 0, twice = 0;
        for (int x : nums) {
            once = (once ^ x) & ~twice;
            twice = (twice ^ x) & ~once;
        }
        return once;
    }
}
```

## 本地复核

基础解 通过 2 + 90 组、对照解 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
