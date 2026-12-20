# 283. 移动零

简单 · 算法 · [原题](https://leetcode.cn/problems/move-zeroes/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../282/README.md) · [下一题](../284/README.md)

原地把所有零移到数组末尾，保留非零数的相对次序。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/move-zeroes/submissions/764026933/) | 75/75 | 4 ms | 59.48% | 20.2 MB | 73.38% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/move-zeroes/submissions/764032672/) | 75/75 | 1 ms | 87.39% | 20.2 MB | 79.14% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用写指针稳定压缩非零项

读指针从左到右扫描，写指针表示下一个非零数应该落到的位置。读写位置相同时跳过赋值，最后统一把剩下的后缀清零。

### 为什么成立

每轮开始时，已写入前缀恰为已读部分中的全部非零元素，顺序一致。写指针从不超过读指针，覆盖动作不会破坏未来输入。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

与数组尾部互换可能使非零项倒序。检查 [0,1,0,2] 处理后仍应先出现 1。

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

### C++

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

### Java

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

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
