# 283. 移动零

Hot 100 · 第 4 题 · 双指针

简单 · 算法 · [原题](https://leetcode.cn/problems/move-zeroes/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../128/README.md) · [下一题](../11/README.md)

把数组中的零全部移到末尾。

**数据范围与要求**　数组含 1 到 10,000 个有符号 32 位整数。须原地修改，非零项要保持相对次序。进阶目标是减少操作次数。

Python 3 本次推荐[对照解](alternative.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。表中同为 99.89% 的时间击败率，展开后为基础解 99.8897%、对照解 99.8886%。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/move-zeroes/submissions/764026933/) | 75/75 | 4 ms | 59.48% | 20.2 MB | 73.38% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/move-zeroes/submissions/764032672/) | 75/75 | 1 ms | 87.39% | 20.2 MB | 79.14% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/move-zeroes/submissions/764185090/) | 75/75 | 0 ms | 100.00% | 23.4 MB | 49.32% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/move-zeroes/submissions/764236034/) | 75/75 | 0 ms | 100.00% | 23.2 MB | 88.49% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/move-zeroes/submissions/764185154/) | 75/75 | 1 ms | 99.89% | 47.1 MB | 38.15% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/move-zeroes/submissions/764236064/) | 75/75 | 1 ms | 99.89% | 47.2 MB | 18.44% |

</div>

## 用写指针稳定压缩非零项

读指针从左到右扫描，写指针表示下一个非零数应该落到的位置。读写位置相同时跳过赋值，最后统一把剩下的后缀清零。

### 手推一例

输入为 `nums = [0,4,0,-2,4]`。

原地修改后的 nums `[4,-2,4,0,0]`。

把遇到的三个非零项依次写到下标 0、1、2，写指针停在 3。最后两个位置补零。两个 4 的先后次序没有变。

### 为什么成立

每轮开始时，已写入前缀恰为已读部分中的全部非零元素，顺序一致。写指针从不超过读指针，覆盖动作不会破坏未来输入。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

与数组尾部互换可能使非零项倒序。检查 [0,1,0,2] 处理后仍应先出现 1。

### 如何选解法

题目要求原地处理且保留非零元素的顺序。若前半段没有零，可以先找第一个空位，跳过所有已经就位的元素。若零很少但集中在开头，后续大部分非零元素仍需要移动。比较两版时可以直接数对原数组的写入次数。

### Python 3 · 基础解

```python
class Solution:
    def moveZeroes(self, nums: list[int]) -> None:
        write = 0
        for read, value in enumerate(nums):
            if value:
                if write != read:
                    nums[write] = value
                write += 1
        for i in range(write, len(nums)):
            nums[i] = 0
```

## 从第一个零开始填补空位

先用列表的内建搜索定位第一个零。之后遇到非零数就放入最早的空位，并把当前下标清零。

每轮开始时，写指针之前的非零序列已有正确顺序，写指针到读指针之间全是零。填入下一个非零值后该性质继续成立。

时间为 O(n)，辅助空间为 O(1)。数组不含零时无需写入。该方法在前段没有零时能跳过很多解释器层面的判断。

### Python 3 · 对照解

```python
class Solution:
    def moveZeroes(self, nums):
        try:
            gap = nums.index(0)
        except ValueError:
            return
        for i in range(gap + 1, len(nums)):
            if nums[i]:
                nums[gap], nums[i] = nums[i], 0
                gap += 1
```

## C++ 与 Java 的实现细节

按原顺序把非零元素写回前缀，最后统一填零。写指针始终不超过读指针，时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    void moveZeroes(vector<int>& nums) {
        int w = 0;
        for (int x : nums)
            if (x != 0) nums[w++] = x;
        while (w < nums.size()) nums[w++] = 0;
    }
};
```

## C++ · 先定位第一个零，再填补空位

跳过开头的连续非零段。之后写指针始终指向第一个零，每遇到非零数就将它移到写指针处，原位置写零。区间内其余元素保持相对顺序。时间 O(n)，辅助空间 O(1)。数组原本有序时不必再写一遍。

### C++ · 对照解

```cpp
class Solution {
public:
    void moveZeroes(vector<int>& nums) {
        int n = nums.size(), w = 0;
        while (w < n && nums[w] != 0)
            ++w;
        for (int r = w + 1; r < n; ++r) {
            if (nums[r] == 0) continue;
            nums[w++] = nums[r];
            nums[r] = 0;
        }
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public void moveZeroes(int[] nums) {
        int w = 0;
        for (int x : nums)
            if (x != 0)
                nums[w++] = x;
        while (w < nums.length) nums[w++] = 0;
    }
}
```

## Java · 先定位第一个零，再填补空位

跳过开头的连续非零段。之后写指针始终指向第一个零，每遇到非零数就将它移到写指针处，原位置写零。区间内其余元素保持相对顺序。时间 O(n)，辅助空间 O(1)。数组原本有序时不必再写一遍。

### Java · 对照解

```java
class Solution {
    public void moveZeroes(int[] nums) {
        int n = nums.length, w = 0;
        while (w < n && nums[w] != 0)
            ++w;
        for (int r = w + 1; r < n; ++r) {
            if (nums[r] == 0) continue;
            nums[w++] = nums[r];
            nums[r] = 0;
        }
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 9,840 组输入用于[专项测试](../check_ordered.py)。在 Hot 100 目录运行 `python3 -B check_ordered.py --only 283` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
