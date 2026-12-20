# 136. 只出现一次的数字

简单 · 算法 · [原题](https://leetcode.cn/problems/single-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../135/README.md) · [下一题](../137/README.md)

数组中恰有一个整数出现一次，其余都出现两次，找出这个整数。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764031120/) | 61/61 | 1 ms | 67.71% | 20.9 MB | 54.56% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764032359/) | 61/61 | 2 ms | 61.82% | 21 MB | 44.51% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764172138/) | 61/61 | 0 ms | 100.00% | 20.1 MB | 89.67% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/single-number/submissions/764172196/) | 61/61 | 1 ms | 99.88% | 46 MB | 90.78% |

</div>

## 对所有整数做异或归约

用零作为初值，遍历所有数并把它们逐个异或进同一个变量。

### 为什么成立

异或满足结合律和交换律。相同两个整数异或得到零，任意整数与零异或仍为自身，因此全部成对元素抵消后只剩目标值。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 个整数`。

### 边界条件

负数也能参与配对抵消。如果其余数字出现三次，一次异或归约不再成立。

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

### C++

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

### Java

```java
class Solution {
    public int singleNumber(int[] nums) {
        int value = 0;
        for (int x : nums) value ^= x;
        return value;
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
