# 169. 多数元素

Hot 100 · 第 97 题 · 技巧

简单 · 算法 · [原题](https://leetcode.cn/problems/majority-element/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../136/README.md) · [下一题](../75/README.md)

找出数组中出现次数超过总长度一半的元素。

**数据范围与要求**　有 1 到 50,000 个整数，每项的绝对值不超过 10⁹。保证有一个值出现次数严格超过一半。进阶目标是线性时间和常数额外空间。

Python 3 本次推荐[第三解](variant.py)。与内存击败率最高的版本相比，时间击败率高 24.86 个百分点，内存击败率低 36.52 个百分点。若优先内存，可看[对照解](alternative.py)。

C++ 先看[对照解](alternative.cpp)。最高成绩的时间和内存击败率均相同，保留并列版本。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 55.06 个百分点，内存击败率低 25.73 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764031187/) | 59/59 | 11 ms | 53.64% | 21.2 MB | 66.98% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764032463/) | 59/59 | 10 ms | 57.73% | 21.2 MB | 69.25% |
| [Python 3 · 第三解](variant.py) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764235183/) | 59/59 | 7 ms | 82.59% | 21.4 MB | 32.73% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764173028/) | 59/59 | 2 ms | 44.29% | 41.1 MB | 78.53% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764235213/) | 59/59 | 0 ms | 100.00% | 41 MB | 94.62% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764237897/) | 59/59 | 0 ms | 100.00% | 41 MB | 94.62% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764173079/) | 59/59 | 1 ms | 100.00% | 62.4 MB | 5.00% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/majority-element/submissions/764235246/) | 59/59 | 2 ms | 44.94% | 62.2 MB | 30.73% |

</div>

## 把不同值两两抵消

维护候选值和票数。票数为零时启用当前值作为候选，遇到相同值加一，遇到不同值减一。

### 手推一例

输入为 `nums = [2,1,1,3,1]`。

输出 `1`。

2 与第一个 1 抵消，第二个 1 与 3 抵消，只剩下 1。题目保证多数元素存在，所以抵消后留下的候选就是答案。

### 为什么成立

一次减票等价于删除一对不同值。每删一对，严格多数元素最多少一个，总长度少两个，因此它仍在剩余集合中占严格多数。最终未被抵消的只能是该值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

如果题目没有承诺存在多数，最终候选还需要第二次遍历确认出现次数。

### 如何选解法

题面保证多数元素出现次数严格超过一半，多数投票可以用常数空间完成。先用内建计数验证首项，命中时能提前返回，未命中时多做一轮扫描。如果题目不再保证存在多数，投票结束后还要统计候选出现的次数。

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

## Python 3 · 先核对边界候选，再用投票法兜底

若首元素在数组中超过一半，可用底层 count 一次确定答案。否则仍用成对抵消法寻找题目保证存在的多数元素。提前检查只改变常数开销，最坏仍为 O(n) 时间和 O(1) 辅助空间，首元素经常是答案时更合适。

### Python 3 · 第三解

```python
class Solution:
    def majorityElement(self, nums):
        first = nums[0]
        if nums.count(first) > len(nums) // 2:
            return first
        candidate = first
        count = 0
        for v in nums:
            if count == 0:
                candidate = v
                count = 1
            elif v == candidate:
                count += 1
            else:
                count -= 1
        return candidate
```

## C++ 与 Java 的实现细节

不同元素两两抵消，每次计数归零才更换候选。出现次数超过一半的数一定留下，题目保证多数元素存在。时间 O(n)，空间 O(1)。

### C++ · 基础解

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

## C++ · 剩余票数不足以推翻候选时立即返回

抵消不同元素后，当前候选还剩 count 张票。若未读元素的数量已经小于 count，即使它们全部反对当前候选也无法将票数降到零。利用题目保证多数元素存在这一前提，可以提前返回。最坏时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int majorityElement(vector<int>& nums) {
        int vote = 0, choice = 0;
        int remaining = nums.size();
        for (int x : nums) {
            if (!vote) choice = x;
            vote += (x == choice ? 1 : -1);
            if (vote > --remaining) break;
        }
        return choice;
    }
};
```

## C++ · 用连续计数验证首项，必要时再做多数投票

先计算首项在整段数组里出现的次数，超过一半就直接返回。该扫描只做相等判断和累加。首项未过半时，再用多数投票抵消不同元素。删掉一对不同元素不会让多数元素失去过半优势，因此最终候选就是题目保证存在的多数元素。时间 O(n)，辅助空间 O(1)。若首项是少数，前一次验证会多走一遍数组。

### C++ · 第三解

```cpp
class Solution {
public:
    int majorityElement(vector<int>& nums) {
        int candidate = nums.front();
        if (count(nums.begin(), nums.end(), candidate) > nums.size() / 2) return candidate;
        int votes = 0;
        for (int x : nums) {
            if (!votes) candidate = x;
            votes += (candidate == x ? 1 : -1);
        }
        return candidate;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 先验证首项，再做多数投票

若首项计数已经超过数组长度的一半，立即返回该值。剩余元素全部等于首项也不足以过半时停止计数，改用成对抵消法。题目保证多数元素存在。最坏时间 O(n)，辅助空间 O(1)，首项出现频繁时可能少读一段数组。

### Java · 对照解

```java
class Solution {
    public int majorityElement(int[] nums) {
        int x = nums[0], count = 0, half = nums.length / 2;
        for (int i = 0; i < nums.length; i++) {
            if (nums[i] == x && ++count > half) return x;
            if (count + nums.length - i - 1 <= half) break;
        }
        int balance = 0;
        for (int v : nums) {
            if (balance == 0) x = v;
            balance += v == x ? 1 : -1;
        }
        return x;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、Python 3 · 第三解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、C++ · 第三解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 11,847 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 169` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
