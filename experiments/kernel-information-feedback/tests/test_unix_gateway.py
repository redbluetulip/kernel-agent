"""Linux CPU-only HTTP/Unix-socket integration; evaluator subprocess is stubbed."""
from pathlib import Path
import importlib.util,json,os,shutil,stat,subprocess,sys,tempfile,threading,time,types,unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

@unittest.skipUnless(sys.platform.startswith('linux'),'pathname socket qualification requires Linux')
class UnixGatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Do not import the trusted evaluator or its GPU dependencies in a CPU test.
        fake=types.ModuleType('process_control')
        fake.run_group=lambda *args,**kwargs:0
        fake.install_cleanup=lambda:None
        spec=importlib.util.spec_from_file_location('unix_gateway_under_test',ROOT/'gateway.py')
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{'process_control':fake}):spec.loader.exec_module(module)
        cls.module=module

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='gateway-cpu-')
        root=Path(self.temp.name)
        self.workspace=root/('long-study-directory-'+'x'*100)/'workspace'
        self.workspace.mkdir(parents=True)
        (self.workspace/'candidate').mkdir()
        (self.workspace/'candidate/candidate.py').write_text('def run(**kwargs): return ()\n')
        self.server=self.module.Gateway(self.workspace,root/'records',
            {'global_gpu_lock':str(root/'gpu.lock')},{'task':'cpu-fixture','shape':'fixture','arm':'feedback_only'})
        self.info={'socket':'.evaluator.sock','capability':self.server.capability}
        (self.workspace/'.evaluator.json').write_text(json.dumps(self.info))
        shutil.copy2(ROOT/'client.py',self.workspace/'client.py')
        def evaluate(command,**kwargs):
            Path(command[-1]).write_text(json.dumps({'all_pass':False,'shapes':{}}))
            return 0
        self.stub=patch.object(self.module,'run_group',evaluate)
        self.stub.start()
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=5)
        self.stub.stop();self.temp.cleanup()

    def call_client(self):
        return subprocess.run([sys.executable,str(self.workspace/'client.py'),'evaluate','candidate'],
            capture_output=True,text=True,timeout=10)

    def test_client_evaluates_over_long_path_socket_with_private_permissions(self):
        socket_path=self.workspace/'.evaluator.sock'
        self.assertGreater(len(str(socket_path).encode()),108)
        self.assertTrue(stat.S_ISSOCK(socket_path.stat().st_mode))
        self.assertEqual(stat.S_IMODE(socket_path.stat().st_mode),0o600)
        result=self.call_client()
        self.assertEqual(result.returncode,0,result.stderr)
        body=json.loads(result.stdout)
        self.assertFalse(body['all_pass'])
        self.assertEqual(body['diagnostics']['format'],'withheld')
        self.assertEqual(len(list(self.server.records.glob('*/visible.json'))),1)
        self.assertNotIn('port',self.info)

    def test_wrong_capability_is_rejected_before_evaluation(self):
        self.info['capability']='incorrect-capability'
        (self.workspace/'.evaluator.json').write_text(json.dumps(self.info))
        result=self.call_client()
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertEqual(json.loads(result.stdout),{'error':'Unauthorized session'})
        self.assertEqual(list(self.server.records.iterdir()),[])

    def test_file_transport_client_evaluates_without_opening_socket(self):
        self.info['transport']='file'
        (self.workspace/'.evaluator.json').write_text(json.dumps(self.info))
        # A file-mode client must never instantiate the socket transport.
        client=self.workspace/'client.py'
        client.write_text(client.read_text().replace("connection=UnixHTTPConnection(workspace/info['socket'])",
            "raise AssertionError('file client attempted socket transport')"))
        result=self.call_client()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertFalse(json.loads(result.stdout)['all_pass'])
        self.assertEqual(len(list(self.server.records.glob('*/visible.json'))),1)
        self.assertEqual(list((self.workspace/'.evaluator-ipc').iterdir()),[])

    def test_file_transport_wrong_capability_is_rejected(self):
        self.info.update(transport='file',capability='incorrect-capability')
        (self.workspace/'.evaluator.json').write_text(json.dumps(self.info))
        result=self.call_client()
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertEqual(json.loads(result.stdout),{'error':'Unauthorized session'})
        self.assertEqual(list(self.server.records.iterdir()),[])

    def test_file_transport_rejects_symlink_request(self):
        ipc=self.workspace/'.evaluator-ipc';ident='a'*32
        target=self.workspace/'do-not-follow.json'
        target.write_text(json.dumps({'capability':self.server.capability,'candidate':'candidate'}))
        (ipc/(ident+'.request.json')).symlink_to(target)
        response=ipc/(ident+'.response.json');deadline=time.monotonic()+5
        while not response.exists() and time.monotonic()<deadline:time.sleep(.05)
        self.assertEqual(json.loads(response.read_text())['status'],400)
        self.assertTrue(target.exists())
        self.assertEqual(list(self.server.records.iterdir()),[])

if __name__=='__main__':unittest.main()
