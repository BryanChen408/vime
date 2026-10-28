#!/usr/bin/python
# -*- coding: UTF-8 -*-

import os
import traceback
import unittest
import testaw
from testtool import tool
from timeout import timeout

global_default_timeout = 300


class MyTestCase1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tool.logger_info('setUpClass：这个类所有用例执行前执行此方法')
        tool.start_dut()

    @classmethod
    def tearDownClass(cls):
        tool.logger_info('tearDownClass：这个类所有用例执行后执行此方法')
        tool.stop_dut()

    def setUp(self):
        tool.logger_info('setUp：这个类的每个测试用例执行前执行此方法')
        tool.case_start(self.id())
        testaw.init_service()

    def tearDown(self):
        tool.logger_info('tearDown：这个类的每个测试用例执行后执行此方法')
        tool.case_finished(self.id())
        tool.send_cmd('init()')

    def assertTrue(self, expr, msg=None):
        if not expr:
            tool.logger_info('Assertion failed: {}\n{}'.format(
                msg or '', ''.join(traceback.format_stack(limit=3))))
            tool.case_failed(self.id())
        super(MyTestCase1, self).assertTrue(expr, msg)

    def assertFalse(self, expr, msg=None):
        if expr:
            tool.case_failed(self.id())
        super(MyTestCase1, self).assertFalse(expr, msg)

    @timeout(global_default_timeout)
    def test_01_room_assignment(self):
        """空闲房间分配、多房间分配、一个企业持有多个房间。"""
        self.assertTrue(testaw.room_status() == ['idle'] * 4)
        self.assertTrue(testaw.command('assign_rooms', 'admin', ['A', 'C'], 'enter1') == 'E000:Success')
        self.assertTrue(testaw.room_status() == ['enter1', 'idle', 'enter1', 'idle'])
        self.assertTrue(testaw.command('assign_rooms', 'admin', ['B'], 'enter2') == 'E000:Success')
        self.assertTrue(testaw.command('assign_rooms', 'admin', ['D'], 'enter3') == 'E000:Success')
        expected = ['enter1', 'enter2', 'enter1', 'enter3']
        self.assertTrue(testaw.room_status() == expected)
        self.assertTrue(testaw.command('assign_rooms', 'admin', ['A'], 'enter2') == 'E001:Fail')
        self.assertTrue(testaw.room_status() == expected)

    @timeout(global_default_timeout)
    def test_02_room_assignment_permission(self):
        """企业管理员和维护员无权分配房间。"""
        for user in testaw.ENTERS + testaw.OPERS:
            self.assertTrue(testaw.command('assign_rooms', user, ['A'], 'enter1') == 'E001:Fail', user)
            self.assertTrue(testaw.room_status() == ['idle'] * 4)

    @timeout(global_default_timeout)
    def test_03_ac_permission_matrix(self):
        """所有用户对各房间正常空调的控制权限。"""
        for room, enter in zip(('A', 'B', 'C'), testaw.ENTERS):
            self.assertTrue(testaw.command('assign_rooms', 'admin', [room], enter) == 'E000:Success')
        owners = {'A': 'enter1', 'B': 'enter2', 'C': 'enter3', 'D': 'idle'}
        for ac in testaw.ACS:
            for user in testaw.USERS:
                self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
                allowed = user == 'admin' or user == owners[ac[0]]
                expected = 'E000:Success' if allowed else 'E001:Fail'
                for name, value in (('set_ac_mode', 'wet'), ('set_ac_temp', 22), ('set_ac_power', 'off')):
                    before = testaw.ac_info(ac)
                    self.assertTrue(testaw.command(name, user, ac, value) == expected,
                                    '{} {} {}'.format(user, name, ac))
                    if not allowed:
                        self.assertTrue(testaw.ac_info(ac) == before)

    @timeout(global_default_timeout)
    def test_04_power_and_off_restrictions(self):
        """关机不能设置模式和温度，开关机保留模式及温度。"""
        for ac in testaw.ACS:
            before = testaw.ac_info(ac)
            self.assertTrue(before == ['cooling', 'normal', 'off', 'fan', '25'])
            for name, value in (('set_ac_mode', 'cold'), ('set_ac_temp', 20)):
                self.assertTrue(testaw.command(name, 'admin', ac, value) == 'E001:Fail')
                self.assertTrue(testaw.ac_info(ac) == before)
            self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_mode', 'admin', ac, 'cold') == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_temp', 'admin', ac, 18) == 'E000:Success')
            for power in ('off', 'on'):
                self.assertTrue(testaw.command('set_ac_power', 'admin', ac, power) == 'E000:Success')
                self.assertTrue(testaw.ac_info(ac) == ['cooling', 'normal', power, 'cold', '18'])

    @timeout(global_default_timeout)
    def test_05_season_switch_reset(self):
        """季节切换重置全部空调，非管理员无权切换。"""
        for season in ('heating', 'cooling'):
            for index, ac in enumerate(testaw.ACS):
                self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
                self.assertTrue(testaw.command('set_ac_mode', 'admin', ac, 'wet') == 'E000:Success')
                self.assertTrue(testaw.command('set_ac_temp', 'admin', ac, 18 + index) == 'E000:Success')
                if index % 2:
                    self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'off') == 'E000:Success')
            before = [testaw.ac_info(ac) for ac in testaw.ACS]
            for user in testaw.ENTERS + testaw.OPERS:
                self.assertTrue(testaw.command('set_season_mode', user, season) == 'E001:Fail')
                self.assertTrue([testaw.ac_info(ac) for ac in testaw.ACS] == before)
            self.assertTrue(testaw.command('set_season_mode', 'admin', season) == 'E000:Success')
            for ac in testaw.ACS:
                self.assertTrue(testaw.ac_info(ac) == [season, 'normal', 'off', 'fan', '25'])

    @timeout(global_default_timeout)
    def test_06_modes_and_temperature_ranges(self):
        """两季节全部模式、16至30度全部输入值。"""
        for season, modes, forbidden in (
            ('heating', (('hot', 20, 30), ('fan', 16, 30), ('wet', 16, 30)), 'cold'),
            ('cooling', (('cold', 16, 26), ('fan', 16, 30), ('wet', 16, 30)), 'hot'),
        ):
            self.assertTrue(testaw.command('set_season_mode', 'admin', season) == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_power', 'admin', 'A1', 'on') == 'E000:Success')
            for mode, low, high in modes:
                self.assertTrue(testaw.command('set_ac_mode', 'admin', 'A1', mode) == 'E000:Success')
                for temp in range(16, 31):
                    before = testaw.ac_info('A1')
                    allowed = low <= temp <= high
                    expected = 'E000:Success' if allowed else 'E001:Fail'
                    self.assertTrue(testaw.command('set_ac_temp', 'admin', 'A1', temp) == expected,
                                    '{} {} {}'.format(season, mode, temp))
                    expected_info = [season, 'normal', 'on', mode, str(temp)] if allowed else before
                    self.assertTrue(testaw.ac_info('A1') == expected_info)
                before = testaw.ac_info('A1')
                self.assertTrue(testaw.command('set_ac_mode', 'admin', 'A1', forbidden) == 'E001:Fail')
                self.assertTrue(testaw.ac_info('A1') == before)

    @timeout(global_default_timeout)
    def test_07_mode_temperature_clamping(self):
        """切换模式时越界温度就近修正，范围内温度保持。"""
        for season, target, low, high in (('heating', 'hot', 20, 30), ('cooling', 'cold', 16, 26)):
            self.assertTrue(testaw.command('set_season_mode', 'admin', season) == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_power', 'admin', 'A1', 'on') == 'E000:Success')
            for source in ('fan', 'wet'):
                for temp in (16, 19, 20, 25, 26, 27, 30):
                    self.assertTrue(testaw.command('set_ac_mode', 'admin', 'A1', source) == 'E000:Success')
                    self.assertTrue(testaw.command('set_ac_temp', 'admin', 'A1', temp) == 'E000:Success')
                    self.assertTrue(testaw.command('set_ac_mode', 'admin', 'A1', target) == 'E000:Success')
                    adjusted = min(high, max(low, temp))
                    self.assertTrue(testaw.ac_info('A1') == [season, 'normal', 'on', target, str(adjusted)])
                    self.assertTrue(testaw.command('set_ac_mode', 'admin', 'A1', source) == 'E000:Success')
                    self.assertTrue(testaw.ac_info('A1') == [season, 'normal', 'on', source, str(adjusted)])

    @timeout(global_default_timeout)
    def test_08_fault_permission_and_recovery(self):
        """故障期间权限、维修操作、恢复快照和维修权限回收。"""
        self.assertTrue(testaw.command('assign_rooms', 'admin', ['A'], 'enter1') == 'E000:Success')
        self.assertTrue(testaw.command('set_ac_power', 'enter1', 'A1', 'on') == 'E000:Success')
        self.assertTrue(testaw.command('set_ac_mode', 'enter1', 'A1', 'cold') == 'E000:Success')
        self.assertTrue(testaw.command('set_ac_temp', 'enter1', 'A1', 18) == 'E000:Success')
        task = testaw.inject_fault('A1')
        self.assertTrue(testaw.task_info(task) == ['A1', 'oper1'])
        self.assertTrue(testaw.ac_info('A1') == ['cooling', 'fault', 'off', 'cold', '18'])
        others = ('admin', 'enter1', 'enter2', 'enter3', 'oper2', 'oper3')
        for user in others:
            before = testaw.ac_info('A1')
            self.assertTrue(testaw.command('set_ac_power', user, 'A1', 'on') == 'E001:Fail')
            self.assertTrue(testaw.ac_info('A1') == before)
        self.assertTrue(testaw.command('set_ac_power', 'oper1', 'A1', 'on') == 'E000:Success')
        for user in others:
            for name, value in (('set_ac_mode', 'wet'), ('set_ac_temp', 24), ('set_ac_power', 'off')):
                before = testaw.ac_info('A1')
                self.assertTrue(testaw.command(name, user, 'A1', value) == 'E001:Fail')
                self.assertTrue(testaw.ac_info('A1') == before)
        self.assertTrue(testaw.command('set_ac_mode', 'oper1', 'A1', 'wet') == 'E000:Success')
        self.assertTrue(testaw.command('set_ac_temp', 'oper1', 'A1', 29) == 'E000:Success')
        self.assertTrue(testaw.ac_info('A1') == ['cooling', 'fault', 'on', 'wet', '29'])
        self.assertTrue(testaw.command('set_ac_power', 'oper1', 'A1', 'off') == 'E000:Success')
        for name, value in (('set_ac_mode', 'fan'), ('set_ac_temp', 23)):
            self.assertTrue(testaw.command(name, 'oper1', 'A1', value) == 'E001:Fail')
        for user in others:
            self.assertTrue(testaw.command('close_task', user, task) == 'E001:Fail')
            self.assertTrue(testaw.task_info(task) == ['A1', 'oper1'])
        self.assertTrue(testaw.command('close_task', 'oper1', task) == 'E000:Success')
        self.assertTrue(testaw.ac_info('A1') == ['cooling', 'normal', 'on', 'cold', '18'])
        self.assertTrue(testaw.oper_tasks('oper1') == [])
        self.assertTrue(testaw.command('get_task_info', task) == 'E001:Fail')
        self.assertTrue(testaw.command('close_task', 'oper1', task) == 'E001:Fail')
        for name, value in (('set_ac_mode', 'fan'), ('set_ac_temp', 23), ('set_ac_power', 'off')):
            before = testaw.ac_info('A1')
            self.assertTrue(testaw.command(name, 'oper1', 'A1', value) == 'E001:Fail')
            self.assertTrue(testaw.ac_info('A1') == before)
        self.assertTrue(testaw.command('set_ac_temp', 'enter1', 'A1', 21) == 'E000:Success')
        self.assertTrue(testaw.ac_info('A1') == ['cooling', 'normal', 'on', 'cold', '21'])

    @timeout(global_default_timeout)
    def test_09_season_blocked_until_all_repaired(self):
        """任意故障存在时禁止季节切换，全部修复后解除。"""
        tasks = []
        for ac in ('A1', 'D3'):
            self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
            tasks.append(testaw.inject_fault(ac))
        for index, oper in enumerate(('oper1', 'oper2')):
            before = [testaw.ac_info(ac) for ac in testaw.ACS]
            self.assertTrue(testaw.command('set_season_mode', 'admin', 'heating') == 'E001:Fail')
            self.assertTrue([testaw.ac_info(ac) for ac in testaw.ACS] == before)
            self.assertTrue(testaw.command('close_task', oper, tasks[index]) == 'E000:Success')
        self.assertTrue(testaw.command('set_season_mode', 'admin', 'heating') == 'E000:Success')
        for ac in testaw.ACS:
            self.assertTrue(testaw.ac_info(ac) == ['heating', 'normal', 'off', 'fan', '25'])

    @timeout(global_default_timeout)
    def test_10_auto_dispatch_capacity_and_force_assignment(self):
        """自动派单顺序、每人三单上限、强制分配突破上限。"""
        owned = {oper: [] for oper in testaw.OPERS}
        pending = []
        order = ('D3', 'A2', 'C1', 'B3', 'A1', 'D1', 'C3', 'B1', 'A3', 'C2', 'D2', 'B2')
        for index, ac in enumerate(order):
            self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
            task = testaw.inject_fault(ac)
            if index < 9:
                oper = testaw.OPERS[index % 3]
                owned[oper].append(task)
            else:
                oper = 'idle'
                pending.append((task, ac))
            self.assertTrue(testaw.task_info(task) == [ac, oper])
            for worker in testaw.OPERS:
                self.assertTrue(sorted(testaw.oper_tasks(worker)) == sorted(owned[worker]))
        task, ac = pending[0]
        for user in testaw.ENTERS + testaw.OPERS:
            self.assertTrue(testaw.command('assign_task', user, task, 'oper1') == 'E001:Fail')
            self.assertTrue(testaw.task_info(task) == [ac, 'idle'])
        for worker in testaw.OPERS:
            self.assertTrue(testaw.command('set_ac_power', worker, ac, 'on') == 'E001:Fail')
        for (task, ac), oper in zip(pending, testaw.OPERS):
            self.assertTrue(testaw.command('assign_task', 'admin', task, oper) == 'E000:Success')
            owned[oper].append(task)
            self.assertTrue(testaw.task_info(task) == [ac, oper])
            self.assertTrue(sorted(testaw.oper_tasks(oper)) == sorted(owned[oper]))
            self.assertTrue(testaw.command('set_ac_power', oper, ac, 'on') == 'E000:Success')
        for oper in testaw.OPERS:
            task = owned[oper][0]
            before = testaw.task_info(task)
            other = 'oper2' if oper == 'oper1' else 'oper1'
            self.assertTrue(testaw.command('assign_task', 'admin', task, other) == 'E001:Fail')
            self.assertTrue(testaw.task_info(task) == before)
        # 全部工单已派发，避免对关闭后自动补派的未明确行为作出假设。
        for oper in testaw.OPERS:
            for task in list(owned[oper]):
                ac = testaw.task_info(task)[0]
                self.assertTrue(testaw.command('close_task', oper, task) == 'E000:Success')
                owned[oper].remove(task)
                self.assertTrue(sorted(testaw.oper_tasks(oper)) == sorted(owned[oper]))
                self.assertTrue(testaw.command('get_task_info', task) == 'E001:Fail')
                self.assertTrue(testaw.ac_info(ac) == ['cooling', 'normal', 'on', 'fan', '25'])

    @timeout(global_default_timeout)
    def test_11_dispatch_uses_current_open_count(self):
        """按当前未关闭工单数派发，关闭后重新参与负载比较。"""
        owned = {oper: [] for oper in testaw.OPERS}
        for ac, oper in zip(('A1', 'A2', 'A3'), testaw.OPERS):
            self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
            task = testaw.inject_fault(ac)
            owned[oper].append(task)
            self.assertTrue(testaw.task_info(task) == [ac, oper])
        self.assertTrue(testaw.command('close_task', 'oper2', owned['oper2'][0]) == 'E000:Success')
        owned['oper2'] = []
        for ac, expected in (('B1', 'oper2'), ('B2', 'oper1')):
            self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
            task = testaw.inject_fault(ac)
            owned[expected].append(task)
            self.assertTrue(testaw.task_info(task) == [ac, expected])
        for oper in testaw.OPERS:
            self.assertTrue(sorted(testaw.oper_tasks(oper)) == sorted(owned[oper]))

    @timeout(global_default_timeout)
    def test_12_repeated_fault_restores_latest_snapshot(self):
        """同一设备再次故障时恢复本次故障前的模式和温度。"""
        self.assertTrue(testaw.command('set_season_mode', 'admin', 'heating') == 'E000:Success')
        for mode, temp in (('hot', 30), ('wet', 16), ('fan', 24)):
            self.assertTrue(testaw.command('set_ac_power', 'admin', 'D3', 'on') == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_mode', 'admin', 'D3', mode) == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_temp', 'admin', 'D3', temp) == 'E000:Success')
            task = testaw.inject_fault('D3')
            self.assertTrue(testaw.task_info(task) == ['D3', 'oper1'])
            self.assertTrue(testaw.command('set_ac_power', 'oper1', 'D3', 'on') == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_mode', 'oper1', 'D3', 'fan') == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_temp', 'oper1', 'D3', 21) == 'E000:Success')
            self.assertTrue(testaw.command('close_task', 'oper1', task) == 'E000:Success')
            self.assertTrue(testaw.ac_info('D3') == ['heating', 'normal', 'on', mode, str(temp)])
            self.assertTrue(testaw.oper_tasks('oper1') == [])


    @timeout(global_default_timeout)
    def test_13_room_assignment_accumulates(self):
        """同一企业分批获配房间，已有房间和空调权限应保留。"""
        expected = ['idle'] * 4
        for rooms in (['B'], ['A', 'D'], ['C']):
            self.assertTrue(testaw.command('assign_rooms', 'admin', rooms, 'enter2') == 'E000:Success')
            for room in rooms:
                expected[testaw.ROOMS.index(room)] = 'enter2'
            self.assertTrue(testaw.room_status() == expected)
            for ac in testaw.ACS:
                if expected[testaw.ROOMS.index(ac[0])] != 'enter2':
                    continue
                self.assertTrue(testaw.command('set_ac_power', 'enter2', ac, 'on') == 'E000:Success')
                self.assertTrue(testaw.command('set_ac_mode', 'enter2', ac, 'cold') == 'E000:Success')
                self.assertTrue(testaw.command('set_ac_temp', 'enter2', ac, 17) == 'E000:Success')
                self.assertTrue(testaw.ac_info(ac) == ['cooling', 'normal', 'on', 'cold', '17'])

    @timeout(global_default_timeout)
    def test_14_nonexistent_and_closed_task(self):
        """不存在和已关闭的工单不能查询、派发或再次关闭。"""
        self.assertTrue(testaw.command('set_ac_power', 'admin', 'A1', 'on') == 'E000:Success')
        task = testaw.inject_fault('A1')
        # 选择格式合法且与唯一现存工单不同的ID。
        missing = '10000000' if task != '10000000' else '10000001'
        before = testaw.ac_info('A1')
        for oper in testaw.OPERS:
            self.assertTrue(testaw.command('assign_task', 'admin', missing, oper) == 'E001:Fail')
            self.assertTrue(testaw.command('close_task', oper, missing) == 'E001:Fail')
        self.assertTrue(testaw.command('get_task_info', missing) == 'E001:Fail')
        self.assertTrue(testaw.task_info(task) == ['A1', 'oper1'])
        self.assertTrue(testaw.ac_info('A1') == before)
        self.assertTrue(testaw.oper_tasks('oper1') == [task])
        for oper in ('oper2', 'oper3'):
            self.assertTrue(testaw.oper_tasks(oper) == [])

        self.assertTrue(testaw.command('close_task', 'oper1', task) == 'E000:Success')
        before = testaw.ac_info('A1')
        for oper in testaw.OPERS:
            self.assertTrue(testaw.command('assign_task', 'admin', task, oper) == 'E001:Fail')
            self.assertTrue(testaw.command('close_task', oper, task) == 'E001:Fail')
            self.assertTrue(testaw.oper_tasks(oper) == [])
            self.assertTrue(testaw.ac_info('A1') == before)
        self.assertTrue(testaw.command('get_task_info', task) == 'E001:Fail')

    @timeout(global_default_timeout)
    def test_15_force_multiple_tasks_to_one_operator(self):
        """未派工单不能被关闭；强制派单允许一人持有六单。"""
        owned = {oper: [] for oper in testaw.OPERS}
        pending = []
        for index, ac in enumerate(testaw.ACS):
            self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
            task = testaw.inject_fault(ac)
            if index < 9:
                owned[testaw.OPERS[index % 3]].append(task)
            else:
                pending.append((task, ac))
                self.assertTrue(testaw.task_info(task) == [ac, 'idle'])

        for task, ac in pending:
            for oper in testaw.OPERS:
                self.assertTrue(testaw.command('close_task', oper, task) == 'E001:Fail')
                self.assertTrue(testaw.task_info(task) == [ac, 'idle'])
            self.assertTrue(testaw.command('assign_task', 'admin', task, 'oper3') == 'E000:Success')
            owned['oper3'].append(task)
            self.assertTrue(testaw.task_info(task) == [ac, 'oper3'])
            for oper in testaw.OPERS:
                self.assertTrue(sorted(testaw.oper_tasks(oper)) == sorted(owned[oper]))
            # 已派发工单也不能再次派给原负责人。
            self.assertTrue(testaw.command('assign_task', 'admin', task, 'oper3') == 'E001:Fail')
            self.assertTrue(sorted(testaw.oper_tasks('oper3')) == sorted(owned['oper3']))
            for oper in ('oper1', 'oper2'):
                self.assertTrue(testaw.command('set_ac_power', oper, ac, 'on') == 'E001:Fail')
            self.assertTrue(testaw.command('set_ac_power', 'oper3', ac, 'on') == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_mode', 'oper3', ac, 'wet') == 'E000:Success')
            self.assertTrue(testaw.command('set_ac_temp', 'oper3', ac, 30) == 'E000:Success')
            self.assertTrue(testaw.ac_info(ac) == ['cooling', 'fault', 'on', 'wet', '30'])

        for task, ac in reversed(pending):
            self.assertTrue(testaw.command('close_task', 'oper3', task) == 'E000:Success')
            owned['oper3'].remove(task)
            self.assertTrue(sorted(testaw.oper_tasks('oper3')) == sorted(owned['oper3']))
            self.assertTrue(testaw.ac_info(ac) == ['cooling', 'normal', 'on', 'fan', '25'])


    @timeout(global_default_timeout)
    def test_16_forced_load_and_remaining_permissions(self):
        """强派工单计入负载；关闭一单不能撤销其他工单权限。"""
        owned = {oper: [] for oper in testaw.OPERS}
        for index, ac in enumerate(testaw.ACS):
            self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
            task = testaw.inject_fault(ac)
            if index < 9:
                oper = testaw.OPERS[index % 3]
            else:
                oper = 'oper1'
                self.assertTrue(testaw.command('assign_task', 'admin', task, oper) == 'E000:Success')
            owned[oper].append((task, ac))

        # 当前负载为6、3、3。关闭oper1四单后，应为2、3、3。
        repaired = []
        for task, ac in list(owned['oper1'][:4]):
            self.assertTrue(testaw.command('close_task', 'oper1', task) == 'E000:Success')
            owned['oper1'].remove((task, ac))
            repaired.append(ac)
            self.assertTrue(sorted(testaw.oper_tasks('oper1')) ==
                            sorted(item[0] for item in owned['oper1']))
            for remaining_task, remaining_ac in owned['oper1']:
                self.assertTrue(testaw.task_info(remaining_task) == [remaining_ac, 'oper1'])
                self.assertTrue(testaw.command('set_ac_power', 'oper1', remaining_ac, 'on') == 'E000:Success')

        # 再关闭oper2一单，负载为2、2、3；新工单依次给oper1、oper2。
        task, ac = owned['oper2'].pop(0)
        self.assertTrue(testaw.command('close_task', 'oper2', task) == 'E000:Success')
        for ac, expected in zip(repaired, ('oper1', 'oper2')):
            task = testaw.inject_fault(ac)
            owned[expected].append((task, ac))
            self.assertTrue(testaw.task_info(task) == [ac, expected])
            for oper in testaw.OPERS:
                self.assertTrue(sorted(testaw.oper_tasks(oper)) ==
                                sorted(item[0] for item in owned[oper]))

    @timeout(global_default_timeout)
    def test_17_pending_task_after_close_observation(self):
        """验证满额后的维修恢复，并记录待派工单是否自动补派。"""
        tasks = []
        for ac in testaw.ACS[:10]:
            self.assertTrue(testaw.command('set_ac_power', 'admin', ac, 'on') == 'E000:Success')
            tasks.append(testaw.inject_fault(ac))
        pending = tasks[-1]
        self.assertTrue(testaw.task_info(pending) == [testaw.ACS[9], 'idle'])
        self.assertTrue(testaw.command('close_task', 'oper2', tasks[1]) == 'E000:Success')
        self.assertTrue(testaw.ac_info(testaw.ACS[1]) == ['cooling', 'normal', 'on', 'fan', '25'])
        self.assertTrue(testaw.command('get_task_info', tasks[1]) == 'E001:Fail')
        # 文档未明确关闭后是否补派。只记录实际结果，不据此猜测预期。
        pending_info = testaw.task_info(pending)
        tool.logger_info('PENDING_AFTER_CLOSE: task={} info={!r}'.format(pending, pending_info))
        for oper in testaw.OPERS:
            tool.logger_info('OPEN_TASKS_AFTER_CLOSE: oper={} tasks={!r}'.format(
                oper, testaw.oper_tasks(oper)))


# 提示：联调函数
# 1. 该方法不要增删改里面的内容，不要加缩进等（总之，不要修改，格式化代码注意缩进）
# 2. 答案用例请写在本函数上方
if __name__ == '__main__':
    logfile = os.path.join(os.path.dirname(__file__), 'udpunittest.log')
    stream = open(logfile, 'w')
    unittest.main(testRunner=unittest.TextTestRunner(stream, verbosity=2))
