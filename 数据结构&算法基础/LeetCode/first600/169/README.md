# 169. 多数元素

简单 · 算法 · [原题](https://leetcode.cn/problems/majority-element/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../168/README.md) · [下一题](../170/README.md)

给定一个保证存在严格多数元素的数组，找出出现次数超过一半的值。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764031187/) | 59/59 | 11 ms | 53.64% | 21.2 MB | 66.98% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764032463/) | 59/59 | 10 ms | 57.73% | 21.2 MB | 69.25% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把不同值两两抵消

维护候选值和票数。票数为零时启用当前值作为候选，遇到相同值加一，遇到不同值减一。

### 为什么成立

一次减票等价于删除一对不同值。每删一对，严格多数元素最多少一个，总长度少两个，因此它仍在剩余集合中占严格多数。最终未被抵消的只能是该值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

如果题目没有承诺存在多数，最终候选还需要第二次遍历确认出现次数。

### Python 3 · 基础解

```python
class Solution:
    def majorityElement(self, nums):
        votes = 0
        for x in nums:
            if votes == 0:
                candidate = x
            votes += 1 if x == candidate else -1
        return candidate
```

## 用频数表直接取最高频项

调用 Counter 统计频数，再从频数表中提取次数最高的一个元素。

超过半数的元素只能有一个，它的频数必然严格高于其余元素。

时间为 期望 O(n)，辅助空间为 O(u)。u 为不同元素数量。字典统计需要额外空间，常数空间场景下保留摩尔投票。

### Python 3 · 对照解

```python
from collections import Counter


class Solution:
    def majorityElement(self, nums):
        return Counter(nums).most_common(1)[0][0]
```

## C++ 与 Java 的实现细节

不同元素两两抵消，每次计数归零才更换候选。出现次数超过一半的数一定留下，题目保证多数元素存在。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int majorityElement(vector<int>& nums) {
        int candidate = 0, count = 0;
        for (int x : nums) {
            if (count == 0) candidate = x;
            count += x == candidate ? 1 : -1;
        }
        return candidate;
    }
};
```

### Java

```java
class Solution {
    public int majorityElement(int[] nums) {
        int candidate = 0, count = 0;
        for (int x : nums) {
            if (count == 0)
                candidate = x;
            count += x == candidate ? 1 : -1;
        }
        return candidate;
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
